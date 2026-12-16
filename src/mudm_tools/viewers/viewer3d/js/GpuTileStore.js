// Tile store: which tiles to load, keep and show, and which slots of each loaded page are visible this
// frame. The rules are those of TileManager.js (forced zoom only), without GPU and without DOM calls; the
// renderer reads the decisions: loadedTiles(), and per page `visible` (one byte per slot) with
// `visibleVersion`, bumped whenever that page's visible set changes.
//
// Loading: `loader.load(url, { origin, smooth })` gives a tile payload (GpuTileWorker.js); the store
// numbers its slots through the feature table, writes those ids into the slot table and hands the payload
// to `sink.addTile(payload)`, which resolves to { pages: [one GPU handle per page], gpuBytes }. Afterwards
// the store keeps only small per-page data (slot ids, draw ranges, visibility, node properties as bytes).
// `sink.removeTile(handle)` frees a tile.
import * as THREE from 'three';
import { ogcBoxToBox3 } from './BoundingVolume.js';
import { OME_ZARR_MEDIA_TYPE } from './ZarrVolume.js';
import { GpuFeatureTable, NO_FEATURE } from './GpuFeatureTable.js';

const MAX_CONCURRENT_LOADS = 6;
const DEFAULT_GPU_MB = 1024;
const STALE_FRAMES = 120;      // ~2 s at 60 fps for stale cleanup
const SELECTION_WARN_THRESHOLD = 5000;  // warn above this many selected without a spatial filter
/** The media type of a 3D raster asset whose voxels are muDM bricks (read by VolumeLayer). */
const BRICKS_MEDIA_TYPE = 'application/vnd.mudm.volume-bricks';
/** The media type of a 3D raster asset stored as one shard file per channel and level (read by byte ranges). */
const SHARD_MEDIA_TYPE = 'application/vnd.mudm.volume-shard';
/** Load errors meaning this renderer cannot draw the dataset (reported through onUnsupported): the tile worker's
 * reasons, and 'worker' (GpuTileLoader: the tile workers cannot start). */
const UNSUPPORTED_REASONS = new Set(['draco', 'transform', 'accessor', 'mode', 'extension', 'worker']);
/** A slotsByGid entry packs pageIndex * SLOT_PACK + slot (a page holds at most 65535 slots). */
const SLOT_PACK = 65536;

/** Load states for tiles. */
const UNLOADED = 0, LOADING = 1, LOADED = 2, FAILED = 3;

const now = () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now());

/** A feature's zoom levels (the keys of its tiles-by-zoom object) as numbers, ascending: its `_zoomKeys` cache. */
const zoomKeysOfTiles = (tiles) => Object.keys(tiles).map(Number).sort((a, b) => a - b);

class TileNode {
    constructor(json, depth, parent) {
        this.depth = depth;
        this.parent = parent;
        this.uri = json.content?.uri ?? null;
        this.geometricError = json.geometricError ?? 0;
        this.box3 = json.boundingVolume?.box
            ? ogcBoxToBox3(json.boundingVolume.box) : null;
        this.children = (json.children ?? [])
            .map(c => new TileNode(c, depth + 1, this));

        // Runtime
        this.loadState = UNLOADED;
        /** LOADED: { handle, gpuBytes, pages: [{ gpu, slotCount, slotGid, slotDraw, visible, visibleVersion,
         *  extrasBytes, extrasOffsets }], slotsByGid: Map<gid, packed[]> }; otherwise null. */
        this.tile = null;
        this.gpuBytes = 0;
        /** GPU bytes the tile had when it was last unloaded (0 before): its admission estimate while unloaded. */
        this.lastGpuBytes = 0;
        this.lastUsedFrame = 0;
    }
}

export class GpuTileStore {
    constructor(baseUrl, { smooth = false, loader, sink, onUnsupported = null, onTileLoaded = null } = {}) {
        /** Opt-in smooth shading (`?smooth=1`): the worker computes vertex normals. */
        this._smooth = !!smooth;
        this.baseUrl = baseUrl.endsWith('/') ? baseUrl : baseUrl + '/';
        this.loader = loader;
        this.sink = sink;
        /** Called with the load error's reason when a tile cannot be drawn here; at most once per dataset. */
        this.onUnsupported = onUnsupported;
        /**
         * Called once per tile that reached the GPU with { uri, fetchMs, parseMs, decodeMs (the worker's timings),
         * uploadMs (sink.addTile), gpuBytes, pages, slots }; a measurement hook.
         */
        this.onTileLoaded = onTileLoaded;
        /** Parsed muDM TileModel descriptor (tilejson.json / tilejson3d.json), or null until init() loads it. */
        this.descriptor = null;
        /**
         * Every volume bricks, shard or OME-Zarr asset of the descriptor (`role: "raster"` with the media type
         * BRICKS_MEDIA_TYPE, SHARD_MEDIA_TYPE or OME_ZARR_MEDIA_TYPE), in its order.
         */
        this.volumeAssets = [];
        /** href template of the first bricks asset, or null (kept for callers that know one volume only). */
        this.volumeAsset = null;
        /** True when the descriptor lists a `role: "volume"` asset (the flat volume sidecar, no longer read). */
        this.volumeLegacy = false;

        /** Feature index: name → {color, acronym, ccf_id, tiles: {zoom: [uri]}} */
        this.featureIndex = {};
        /** Feature ids, colours and highlight for the GPU; rebuilt by init() from the feature index. */
        this.featureTable = new GpuFeatureTable(this.featureIndex);
        this.maxZoom = 3;

        /** Real-world meters per world unit (for the scale bar); nm by default (EM datasets). */
        this.metersPerUnit = 1e-9;

        /** URI → TileNode for all nodes in the hierarchy. Indexed under multiple
         * keys per node (full uri, bare id, canonical z/x/y/d), so NEVER iterate
         * .values() for counting — use _allNodes (deduplicated) instead. */
        this.nodeByUri = new Map();
        /** Deduplicated set of every TileNode (one entry per node) for iteration and stats. */
        this._allNodes = new Set();

        /** Currently selected feature names. */
        this.selectedFeatures = new Set();

        /** Always 'forced': every feature at the user-chosen zoom level. */
        this.lodMode = 'forced';
        /** Zoom level for forced mode. */
        this.forcedZoom = 3;

        /** Main-view opacity (0..1). 1 = solid. */
        this.opacity = 1;

        /** GPU memory budget in MB (configurable via slider). */
        this.maxGpuMB = DEFAULT_GPU_MB;

        /** Per selected feature: { activeZoom } (the zoom shown last). */
        this._featureState = new Map();

        // Tiles protected from eviction (active + transition target)
        this._protectedUris = new Set();
        // Estimated resident bytes of the protected set this frame (admission control).
        this._protectedBytes = 0;
        // Running-average GPU bytes per tile, used to budget not-yet-loaded tiles
        // before they are fetched. Seeded at 2 MB; self-corrects as tiles load.
        this._avgTileBytes = 2 * 1024 * 1024;
        this._avgSamples = 0;

        // Traversal state
        this.root = null;
        /** [x, y, z]: centre of the root box, subtracted from positions in the worker; [0, 0, 0] without tiles. */
        this.origin = [0, 0, 0];
        this._frustum = new THREE.Frustum();
        this._projScreenMatrix = new THREE.Matrix4();
        this._pendingLoads = 0;
        this._loadQueue = [];
        this._frameNumber = 0;
        // Render-on-demand: set true whenever something the frame shows changed
        // (a load or unload finished, colours, highlight, opacity).
        this._dirty = false;
        // Bumped by switchPyramid: a load started under an older generation leaves the current one alone.
        this._generation = 0;
        this._unsupportedGeneration = -1;

        // Stats
        this.loadedCount = 0;
        this.visibleCount = 0;   // visible slots of loaded tiles this frame
        this.gpuMB = '0.0';
        this.zoomDistribution = '';  // e.g. "z2:3 z3:12"

        // Spatial filter (set by overview panel)
        this._spatialFilter = null;  // { center: THREE.Vector3, ring: number } or null

        // --- Per-frame hot-path caches (decouple update() cost from selection size) ---
        // Parsed tile coords per URI (a URI->{z,x,y,d} mapping never changes).
        this._coordCache = new Map();
        // Spatial-filter center tile {cx,cy,cd} per zoom; rebuilt when the filter moves.
        this._selCenterByZoom = [];
        // Pre-culled list of selected features that actually have a tile inside the
        // current spatial box at their display zoom. null = "no filter, iterate every
        // selected feature". Recomputed only when the selection / filter / forced zoom
        // changes, NOT per frame.
        this._activeFeatures = null;
        this._activeDirty = true;
        this._activeForcedZoom = -1;
        this._filterToken = 0;        // bumped on every setSpatialFilter (incl. moves)
        this._activeFilterToken = -1;
        // _frustumFilter's verdict per tile uri (in the frustum and in the spatial box), for one update() only:
        // cleared there as soon as the frustum is set, and again when it returns. Nothing inside update() moves the
        // frustum, the box or a node.
        this._tileVerdict = new Map();

        this._utf8 = null;            // TextDecoder for propsFor, made on first use
    }

    /**
     * @param {object|null} featuresData - already-parsed features.json, reused instead of
     *   re-fetching/re-parsing when provided.
     * @param {string|null} descriptorName - the pyramid entry's own descriptor file name
     *   (its `tilejson` field); tried before the two standard names.
     */
    async init(featuresData = null, descriptorName = null) {
        this.descriptor = null;   // reset per pyramid; set below only when a descriptor loads
        this.volumeAssets = [];
        this.volumeAsset = null;
        this.volumeLegacy = false;

        // The descriptor the pyramid entry names (when it names one), then tilejson.json, then the legacy
        // tilejson3d.json (same schema). The first that loads wins.
        const tried = new Set();
        for (const name of [descriptorName, 'tilejson.json', 'tilejson3d.json']) {
            if (!name || tried.has(name)) continue;
            tried.add(name);
            try {
                const tjResp = await fetch(this.baseUrl + name);
                if (!tjResp.ok) continue;
                const tjData = await tjResp.json();
                this.maxZoom = tjData.maxzoom ?? this.maxZoom;
                this.metersPerUnit = tjData.meters_per_unit ?? this.metersPerUnit;
                this.idFields = new Set(tjData.id_fields ?? []);
                this._encodings = tjData.encodings ?? null;
                this.descriptor = tjData;
                break;
            } catch (_) {
                // unreadable descriptor — try the next name, else fall back to features.json metadata
            }
        }
        // The volumes declared by the descriptor: its bricks, shard and OME-Zarr assets, and whether it
        // still lists the flat sidecar.
        const assets = this.descriptor?.assets ?? [];
        this.volumeAssets = assets.filter(a => a.role === 'raster' && (a.media_type === BRICKS_MEDIA_TYPE || a.media_type === SHARD_MEDIA_TYPE || a.media_type === OME_ZARR_MEDIA_TYPE));
        this.volumeAsset = this.volumeAssets[0]?.href ?? null;
        this.volumeLegacy = assets.some(a => a.role === 'volume');

        const tilesetResp = await fetch(this.baseUrl + 'tileset.json');
        if (!tilesetResp.ok && (this.volumeAssets.length > 0 || this.volumeLegacy)) {
            // A volume-only dataset: no mesh tiles and no features to index.
            this.root = null;
            this.featureIndex = {};
            this.featureTable = new GpuFeatureTable(this.featureIndex);
            this.origin = [0, 0, 0];
            this._recalcStats();
            this.visibleCount = 0;
            this.zoomDistribution = '';
            console.log('[GpuTileStore] init: volume-only dataset, no tiles');
            return;
        }
        const tileset = await tilesetResp.json();
        this.root = new TileNode(tileset.root, 0, null);
        this._indexNodes(this.root);
        this.origin = this.root.box3 ? this.root.box3.getCenter(new THREE.Vector3()).toArray() : [0, 0, 0];

        let data = featuresData;
        if (!data) {
            const featResp = await fetch(this.baseUrl + 'features.json');
            data = await featResp.json();
        }
        // Fall back to features.json for maxZoom and idFields if no descriptor loaded
        if (!this.idFields || this.idFields.size === 0) {
            const collProps = data.properties ?? {};
            this.maxZoom = collProps.max_zoom ?? data.max_zoom ?? this.maxZoom;
            this.idFields = new Set(collProps.id_fields ?? data.id_fields ?? []);
        }
        if (Array.isArray(data.features)) {
            // MicroJSON format: array of {type, id, geometry, properties}
            this.featureIndex = {};
            for (const feat of data.features) {
                const name = feat.id ?? feat.properties?.name ?? '';
                if (!name) continue;
                // Build zoom-keyed tile dict from geometry.tiles (flat list)
                const tiles = feat.geometry?.tiles ?? [];
                const byZoom = {};
                for (const t of tiles) {
                    const z = t.split('/')[0];
                    (byZoom[z] ??= []).push(t);
                }
                this.featureIndex[name] = { ...feat.properties, tiles: byZoom, _zoomKeys: zoomKeysOfTiles(byZoom) };
            }
        } else {
            // Legacy format: dict keyed by name
            this.featureIndex = data.features;
            for (const name in this.featureIndex) {
                const feat = this.featureIndex[name];
                if (feat && feat.tiles) feat._zoomKeys = zoomKeysOfTiles(feat.tiles);
            }
        }
        this.featureTable = new GpuFeatureTable(this.featureIndex);

        console.log(
            `[GpuTileStore] init: ${this._allNodes.size} tiles indexed, ` +
            `${Object.keys(this.featureIndex).length} features, maxZoom=${this.maxZoom}`
        );
    }

    /**
     * Switch to a different pyramid. Unloads everything and re-inits. Loads still in flight belong to the
     * old generation: they hand their GPU handle back to the sink and change nothing here.
     * @param {string} newBaseUrl - new base URL for tiles (e.g. '/tiles/2020-11-26/3dtiles/')
     * @param {object|null} featuresData - already-parsed features.json to reuse (optional)
     * @param {string|null} descriptorName - the pyramid entry's descriptor file name (optional)
     */
    async switchPyramid(newBaseUrl, featuresData = null, descriptorName = null) {
        this._generation++;
        // Unload all tiles
        for (const node of this._allNodes) {
            if (node.loadState === LOADED) {
                this._unloadNode(node);
            }
        }

        // Clear all state
        this.nodeByUri.clear();
        this._allNodes.clear();
        this.root = null;
        this.featureIndex = {};
        this.featureTable = new GpuFeatureTable(this.featureIndex);
        this.selectedFeatures = new Set();
        this._featureState.clear();
        this._protectedUris.clear();
        this._spatialFilter = null;
        this._loadQueue = [];
        this._pendingLoads = 0;
        this._frameNumber = 0;
        // Hot-path caches keyed by the old pyramid's URIs/features — drop them.
        this._coordCache.clear();
        this._selCenterByZoom = [];
        this._activeFeatures = null;
        this._activeDirty = true;
        this._filterToken++;
        this._recalcStats();

        // Set new URL and re-init
        this.baseUrl = newBaseUrl.endsWith('/') ? newBaseUrl : newBaseUrl + '/';
        await this.init(featuresData, descriptorName);
    }

    _indexNodes(node) {
        if (node.uri) {
            this._allNodes.add(node);
            this.nodeByUri.set(node.uri, node);
            // Also index by bare tile ID (without extension) for new format
            const bareId = node.uri.replace(/\.[^.]+$/, '');
            this.nodeByUri.set(bareId, node);
            // And by the canonical "z/x/y/d" tile id, stripping any directory prefix the
            // tileset bakes into content.uri (a catalog-layout tileset roots its URIs under
            // "3dtiles/"), since features.json references tiles by bare "z/x/y/d". node.uri
            // (possibly prefixed) is still used to fetch the GLB.
            const canon = bareId.match(/(\d+\/\d+\/\d+\/\d+)$/);
            if (canon && canon[1] !== bareId) this.nodeByUri.set(canon[1], node);
            /** The node's tile id as features.json names it ("z/x/y/d" when the uri has one). */
            node.tileId = canon ? canon[1] : bareId;
        }
        for (const child of node.children) this._indexNodes(child);
    }

    /**
     * Called when feature selection changes.
     */
    setSelectedFeatures(selectedNames) {
        this.selectedFeatures = new Set(selectedNames);
        this._activeDirty = true;   // selection changed → re-cull active features
        // Clean up state for deselected features
        for (const name of this._featureState.keys()) {
            if (!this.selectedFeatures.has(name)) {
                this._featureState.delete(name);
            }
        }
    }

    /** Main-view opacity (0..1); the renderer reads `opacity`. */
    setOpacity(value) {
        this.opacity = value;
        this._dirty = true;
    }

    /**
     * Set spatial filter for tile loading. When set, only tiles within
     * the selection cube (center tile + ring neighbors) are loaded.
     * @param {THREE.Vector3|null} worldCenter - crosshair world position, or null to clear
     * @param {number} ring - neighbor ring count (0, 1, or 2)
     */
    setSpatialFilter(worldCenter, ring) {
        const wasActive = !!this._spatialFilter;
        this._spatialFilter = worldCenter ? { center: worldCenter, ring } : null;
        const isActive = !!this._spatialFilter;

        // The box moved (or toggled): invalidate the per-zoom center cache and the
        // pre-culled active-feature list so both are rebuilt against the new box.
        this._selCenterByZoom = [];
        this._filterToken++;
        this._activeDirty = true;

        // When switching filter on/off, reset per-feature state so stale
        // activeZoom values from the previous mode don't persist.
        if (wasActive !== isActive) {
            for (const state of this._featureState.values()) {
                state.activeZoom = null;
            }
        }
    }

    /**
     * Parse tile coordinates from a URI like "3/2/1/5.glb".
     * @returns {{z: number, x: number, y: number, d: number}|null}
     */
    _parseTileUri(uri) {
        const match = uri.match(/^(\d+)\/(\d+)\/(\d+)\/(\d+)(?:\.glb)?$/);
        if (!match) return null;
        return { z: +match[1], x: +match[2], y: +match[3], d: +match[4] };
    }

    /** Parse + memoize tile coords for a URI (a URI's z/x/y/d never change). */
    _coords(uri) {
        let c = this._coordCache.get(uri);
        if (c === undefined) {
            c = this._parseTileUri(uri);
            this._coordCache.set(uri, c);
        }
        return c;
    }

    /** Spatial-filter center tile {cx,cy,cd} at a zoom level, cached per filter move. */
    _selCenterAtZoom(z) {
        let c = this._selCenterByZoom[z];
        if (c) return c;
        const bounds = this.root.box3;
        const min = bounds.min;
        const sx = bounds.max.x - min.x, sy = bounds.max.y - min.y, sz = bounds.max.z - min.z;
        const n = Math.pow(2, z);
        const center = this._spatialFilter.center;
        c = {
            cx: Math.min(Math.floor((center.x - min.x) / sx * n), n - 1),
            cy: Math.min(Math.floor((center.y - min.y) / sy * n), n - 1),
            cd: Math.min(Math.floor((center.z - min.z) / sz * n), n - 1),
        };
        this._selCenterByZoom[z] = c;
        return c;
    }

    /**
     * Check if a tile URI is within the spatial selection cube.
     * Converts the world-space crosshair to tile coordinates at the tile's zoom level.
     */
    _isTileInSelection(uri) {
        if (!this._spatialFilter || !this.root?.box3) return true;
        const tile = this._coords(uri);
        if (!tile) return true;

        const c = this._selCenterAtZoom(tile.z);
        const r = this._spatialFilter.ring;
        return Math.abs(tile.x - c.cx) <= r
            && Math.abs(tile.y - c.cy) <= r
            && Math.abs(tile.d - c.cd) <= r;
    }

    /**
     * Set color-by-attribute mode. Pass null to restore original colors.
     * @param {string|null} attribute - feature metadata key to color by
     * @param {Map<string, string>|null} palette - value → colour string map
     */
    setColorBy(attribute, palette) {
        this.featureTable.setColorBy(attribute, palette);
        this._dirty = true;
    }

    /** Hover highlight for a feature (the renderer brightens it). */
    setFeatureHighlight(name, on) {
        this.featureTable.setHighlight(name, on);
        this._dirty = true;
    }

    _getFeatureState(name) {
        let state = this._featureState.get(name);
        if (!state) {
            state = { activeZoom: null };
            this._featureState.set(name, state);
        }
        return state;
    }

    /**
     * Rebuild the pre-culled list of selected features that can actually render
     * under the current spatial filter — those with at least one tile inside the
     * selection box at their display zoom. Without a filter, any selected feature
     * may be visible anywhere: null = "use selectedFeatures".
     *
     * A feature's display tile is at `dz = bestAvailableZoom(forcedZoom)`, and the
     * per-zoom box shrinks as zoom increases, so testing dz alone admits the
     * finer-fallback path too. Not mirrored: the over-budget `_showAnyLoadedZoom`
     * coarse fallback (a boundary feature that would show a coarse tile bleeding
     * outside the box is skipped, in line with the filter's intent).
     */
    _recomputeActiveFeatures() {
        this._activeForcedZoom = this.forcedZoom;
        this._activeFilterToken = this._filterToken;
        this._activeDirty = false;

        if (!this._spatialFilter) {
            this._activeFeatures = null;
            return;
        }

        const active = [];
        for (const name of this.selectedFeatures) {
            const feat = this.featureIndex[name];
            if (!feat) continue;
            const dz = this._bestAvailableZoom(feat, this.forcedZoom);
            if (dz === null) continue;
            const uris = feat.tiles[String(dz)];
            if (!uris) continue;
            for (let i = 0; i < uris.length; i++) {
                if (this._isTileInSelection(uris[i])) { active.push(name); break; }
            }
        }
        this._activeFeatures = active;
    }

    // ----- Per-frame update ---------------------------------------------------

    update(camera) {
        if (!this.root) return;
        this._frameNumber++;

        // Ensure camera matrices are current (OrbitControls.update() does NOT
        // call updateMatrixWorld, so matrixWorldInverse can be stale).
        camera.updateMatrixWorld(true);

        // Frustum from the camera matrices, in the camera's clip-space convention:
        // WebGPU depth runs 0..1, and read as -1..1 the near plane would be wrong.
        this._projScreenMatrix.multiplyMatrices(
            camera.projectionMatrix, camera.matrixWorldInverse,
        );
        this._frustum.setFromProjectionMatrix(this._projScreenMatrix, camera.coordinateSystem);
        this._tileVerdict.clear();

        // Phase 0: remember every loaded page's visible slots, then hide them all.
        for (const node of this._allNodes) {
            if (node.loadState !== LOADED) continue;
            for (const page of node.tile.pages) {
                page._prevVisible.set(page.visible);
                page.visible.fill(0);
            }
        }

        this.visibleCount = 0;
        const zoomCounts = {};
        this._protectedUris.clear();
        this._protectedBytes = 0;
        const maxBytes = this.maxGpuMB * 1024 * 1024;

        // Rebuild the load queue from scratch each frame so it only ever holds THIS
        // frame's still-wanted tiles. Tiles that were merely QUEUED (not yet in flight)
        // revert to UNLOADED so this frame can re-decide whether they are still wanted;
        // in-flight loads (counted in _pendingLoads, already off the queue) are untouched.
        for (const node of this._loadQueue) {
            if (node.loadState === LOADING) node.loadState = UNLOADED;
        }
        this._loadQueue.length = 0;

        // At very large selections with no spatial filter, warn (throttled). Admission
        // control below still bounds GPU memory, but a spatial filter loads faster.
        if (!this._spatialFilter &&
            this.selectedFeatures.size > SELECTION_WARN_THRESHOLD &&
            this._frameNumber % 180 === 1) {
            console.warn(
                `[GpuTileStore] ${this.selectedFeatures.size} features selected with no ` +
                `spatial filter. GPU residency is capped at ${this.maxGpuMB} MB (nearest ` +
                `tiles win); enable a spatial filter for faster, more focused loading.`
            );
        }

        // Phase 1: per-feature zoom decision + tile display, over the features that can
        // render under the current spatial filter (pre-culled list, recomputed lazily
        // when the selection, the filter box or the forced zoom changed).
        if (this._activeDirty
            || this.forcedZoom !== this._activeForcedZoom
            || this._filterToken !== this._activeFilterToken) {
            this._recomputeActiveFeatures();
        }
        const featureList = this._activeFeatures || this.selectedFeatures;
        for (const name of featureList) {
            const feat = this.featureIndex[name];
            if (!feat) continue;

            const state = this._getFeatureState(name);

            // Find best available zoom for this feature
            let desiredZoom = this._bestAvailableZoom(feat, this.forcedZoom);
            if (desiredZoom === null) continue;

            // Admission control. Estimate the cost of this feature's in-frustum tiles
            // at the desired zoom. If admitting them would exceed the GPU budget,
            // downgrade to the coarsest available zoom; if even that will not fit,
            // admit nothing new this frame so resident memory stays bounded
            // (already-loaded tiles still show but remain evictable).
            let desiredUris = this._frustumFilter(feat.tiles[String(desiredZoom)] || []);
            let cost = this._newCost(desiredUris);
            let admit = true;
            if (this._protectedBytes + cost > maxBytes) {
                const coarsest = this._coarsestZoom(feat);
                if (coarsest !== null && coarsest !== desiredZoom) {
                    const coarseUris = this._frustumFilter(feat.tiles[String(coarsest)] || []);
                    const coarseCost = this._newCost(coarseUris);
                    if (coarseUris.length && this._protectedBytes + coarseCost <= maxBytes) {
                        desiredZoom = coarsest;
                        desiredUris = coarseUris;
                        cost = coarseCost;
                    } else {
                        admit = false;
                    }
                } else {
                    admit = false;
                }
            }

            if (!admit) {
                // Over budget: do not protect or enqueue new tiles for this feature.
                // Keep showing whatever is already loaded so it does not vanish, but
                // leave it evictable so the budget can be honored.
                this._showAnyLoadedZoom(feat, name, state);
                const dz = state.activeZoom ?? desiredZoom;
                zoomCounts[dz] = (zoomCounts[dz] || 0) + 1;
                continue;
            }

            // Protect the admitted (in-frustum, budgeted) tiles from eviction,
            // billing each unique tile to the budget exactly once.
            for (const uri of desiredUris) {
                if (!this._protectedUris.has(uri)) {
                    this._protectedUris.add(uri);
                    this._protectedBytes += this._estBytesOne(uri);
                }
            }
            // When a spatial filter is active, also protect the active-zoom fallback
            // we may still be showing during a transition.
            if (!this._spatialFilter || state.activeZoom >= desiredZoom) {
                this._protectTiles(feat, state.activeZoom);
            }

            // Are all in-frustum tiles at desired zoom loaded?
            const allLoaded = desiredUris.length > 0 && desiredUris.every(uri => {
                const node = this.nodeByUri.get(uri);
                return node?.loadState === LOADED;
            });

            if (allLoaded) {
                // Transition complete
                state.activeZoom = desiredZoom;
                for (const uri of desiredUris) {
                    this._showTileFeature(uri, name);
                }
            } else {
                // Enqueue desired tiles for loading
                for (const uri of desiredUris) {
                    const node = this.nodeByUri.get(uri);
                    if (node?.loadState === UNLOADED) this._enqueueLoad(node);
                }

                // Show any already-loaded desired-zoom tiles (progressive); this also
                // refreshes their lastUsedFrame so they survive eviction.
                for (const uri of desiredUris) {
                    this._showTileFeature(uri, name);
                }

                // Also show fallback at current activeZoom for full coverage.
                // When spatial filter is active, skip coarser zoom fallbacks —
                // they cover the entire dataset and would show content outside
                // the selection region.
                if (state.activeZoom !== null &&
                    (!this._spatialFilter || state.activeZoom >= desiredZoom)) {
                    const fallbackUris = this._frustumFilter(
                        feat.tiles[String(state.activeZoom)] || [],
                    );
                    for (const uri of fallbackUris) {
                        this._showTileFeature(uri, name);
                    }
                } else if (!this._spatialFilter) {
                    // No activeZoom yet — show any loaded zoom as initial fallback
                    // (only without spatial filter, to avoid showing global tiles)
                    this._showAnyLoadedZoom(feat, name, state);
                }
            }

            // Track zoom distribution
            const displayZoom = state.activeZoom ?? desiredZoom;
            zoomCounts[displayZoom] = (zoomCounts[displayZoom] || 0) + 1;
        }

        // Build zoom stats string
        this.zoomDistribution = Object.entries(zoomCounts)
            .sort((a, b) => a[0] - b[0])
            .map(([z, n]) => `z${z}:${n}`)
            .join(' ');

        this._processQueue();
        this._evict();
        this._recalcStats();

        // A page whose visible set changed this frame gets a new visibleVersion.
        for (const node of this._allNodes) {
            if (node.loadState !== LOADED) continue;
            for (const page of node.tile.pages) {
                const now = page.visible, before = page._prevVisible;
                for (let s = 0; s < now.length; s++) {
                    if (now[s] !== before[s]) { page.visibleVersion++; break; }
                }
            }
        }
        this._tileVerdict.clear();   // the verdicts hold for this update() only
    }

    /**
     * Mark tiles for a feature at a given zoom as protected from eviction.
     * When a spatial filter is active, only tiles inside the selection are protected.
     */
    _protectTiles(feat, zoom) {
        if (zoom === null || zoom === undefined) return;
        const uris = feat.tiles[String(zoom)];
        if (!uris) return;
        for (const uri of uris) {
            if (this._isTileInSelection(uri)) {
                this._protectedUris.add(uri);
            }
        }
    }

    /**
     * Filter URIs to only those whose tile bounding box intersects the frustum
     * AND falls within the spatial selection (if active). Each uri is tested once per update()
     * (_tileVerdict), however many features list it. Only valid inside update(), which sets the frustum.
     */
    _frustumFilter(uris) {
        return uris.filter(uri => {
            let inside = this._tileVerdict.get(uri);
            if (inside === undefined) {
                const node = this.nodeByUri.get(uri);
                inside = !!node?.box3 && this._frustum.intersectsBox(node.box3) && this._isTileInSelection(uri);
                this._tileVerdict.set(uri, inside);
            }
            return inside;
        });
    }

    /** Make every slot of a feature visible in a loaded tile (slots without a feature id never are). */
    _showTileFeature(uri, featureName) {
        const node = this.nodeByUri.get(uri);
        if (!node || node.loadState !== LOADED) return;
        node.lastUsedFrame = this._frameNumber;
        const gid = this.featureTable.idOf(featureName);
        if (gid === NO_FEATURE) return;
        const packed = node.tile.slotsByGid.get(gid);
        if (!packed) return;
        for (const p of packed) {
            const pageIndex = Math.floor(p / SLOT_PACK);
            const visible = node.tile.pages[pageIndex].visible, slot = p - pageIndex * SLOT_PACK;
            if (visible[slot]) continue;
            visible[slot] = 1;
            this.visibleCount++;
        }
    }

    /**
     * Fallback: find any loaded zoom for a feature and show it.
     */
    _showAnyLoadedZoom(feat, name, state) {
        // Prefer higher zoom levels (more detail): cached keys are ascending, walk down.
        const zk = this._zoomKeysOf(feat);
        for (let i = zk.length - 1; i >= 0; i--) {
            const z = zk[i];
            const uris = this._frustumFilter(feat.tiles[String(z)] || []);
            const loadedUris = uris.filter(uri => {
                const node = this.nodeByUri.get(uri);
                return node?.loadState === LOADED;
            });
            if (loadedUris.length > 0) {
                state.activeZoom = z;
                for (const uri of loadedUris) {
                    this._showTileFeature(uri, name);
                }
                return;
            }
        }
    }

    /** Numeric tile-zoom levels available for a feature, ascending, cached on the
     * feature (feat.tiles is built once and never mutated). init() fills the cache
     * when the dataset opens, so the first frame after a large selection does not. */
    _zoomKeysOf(feat) {
        let zk = feat._zoomKeys;
        if (!zk) {
            zk = zoomKeysOfTiles(feat.tiles);
            feat._zoomKeys = zk;
        }
        return zk;
    }

    /**
     * Find the closest available zoom level for a feature.
     */
    _bestAvailableZoom(feat, targetZoom) {
        const available = this._zoomKeysOf(feat);
        if (available.length === 0) return null;

        let best = available[0];
        let bestDiff = Math.abs(best - targetZoom);
        for (let i = 1; i < available.length; i++) {
            const z = available[i];
            const diff = Math.abs(z - targetZoom);
            if (diff < bestDiff || (diff === bestDiff && z > best)) {
                best = z;
                bestDiff = diff;
            }
        }
        return best;
    }

    /** Estimated resident GPU bytes for ONE tile (real size if loaded, else its size when it was last loaded, else the
     * running average). An evicted tile that did not fit is thus not admitted again on a smaller guess. */
    _estBytesOne(uri) {
        const node = this.nodeByUri.get(uri);
        if (node && node.loadState === LOADED && node.gpuBytes > 0) return node.gpuBytes;
        return node && node.lastGpuBytes > 0 ? node.lastGpuBytes : this._avgTileBytes;
    }

    /** Cost (estimated bytes) of admitting these URIs, counting only tiles NOT
     * already protected this frame (a shared tile is billed once, not once per feature). */
    _newCost(uris) {
        let bytes = 0;
        for (const uri of uris) {
            if (!this._protectedUris.has(uri)) bytes += this._estBytesOne(uri);
        }
        return bytes;
    }

    /** Coarsest (numerically smallest) zoom level available for a feature. */
    _coarsestZoom(feat) {
        const zk = this._zoomKeysOf(feat);   // ascending → first is coarsest
        return zk.length ? zk[0] : null;
    }

    // ----- Tile loading -------------------------------------------------------

    _enqueueLoad(node) {
        if (node.loadState !== UNLOADED) return;
        node.loadState = LOADING;
        this._loadQueue.push(node);
    }

    _processQueue() {
        while (this._loadQueue.length > 0 && this._pendingLoads < MAX_CONCURRENT_LOADS) {
            const node = this._loadQueue.shift();
            if (node.loadState !== LOADING) continue;
            this._pendingLoads++;
            this._loadTile(node);
        }
    }

    async _loadTile(node) {
        const generation = this._generation;
        try {
            const payload = await this.loader.load(this.baseUrl + node.uri, { origin: this.origin, smooth: this._smooth });
            if (generation !== this._generation) return;
            const tile = this._numberSlots(payload);
            const uploadStart = now();
            const handle = await this.sink.addTile(payload);
            const uploadMs = now() - uploadStart;
            if (generation !== this._generation) {
                this.sink.removeTile(handle);
                return;
            }
            // From here on only the small per-page data of `tile` is kept; the payload's vertex, index,
            // normal and slot-table buffers are the sink's.
            tile.handle = handle;
            tile.gpuBytes = handle.gpuBytes;
            tile.pages.forEach((page, i) => { page.gpu = handle.pages[i]; });
            node.tile = tile;
            node.gpuBytes = handle.gpuBytes;
            node.loadState = LOADED;
            // Maintain a running average tile size for admission-control estimates.
            if (node.gpuBytes > 0) {
                this._avgSamples++;
                this._avgTileBytes += (node.gpuBytes - this._avgTileBytes) / this._avgSamples;
            }
            // Give newly loaded tiles a recent timestamp so they survive
            // stale eviction long enough for transition to complete.
            node.lastUsedFrame = this._frameNumber;
            if (payload.skipped?.length) {
                console.warn(`[GpuTileStore] ${node.uri}: ${payload.skipped.length} feature(s) too large for one GPU buffer, not drawn: ${payload.skipped.slice(0, 5).join(', ')}`);
            }
            if (this.onTileLoaded) this._reportLoaded(node, payload, tile, uploadMs);
        } catch (e) {
            if (generation !== this._generation) return;
            console.warn(`Failed to load ${node.uri}:`, e);
            node.loadState = FAILED;
            if (e && UNSUPPORTED_REASONS.has(e.reason)) this._reportUnsupported(e.reason);
        } finally {
            if (generation === this._generation) {
                this._pendingLoads--;
                this._dirty = true;   // async load completed → repaint once
            }
        }
    }

    /**
     * Give each slot of a payload its feature id (NO_FEATURE when its name is not in the feature index),
     * also in the slot table the sink uploads, and build the tile's small per-page records.
     */
    _numberSlots(payload) {
        const slotsByGid = new Map();
        const pages = payload.pages.map((p, pageIndex) => {
            const n = p.slotCount;
            const slotGid = new Uint32Array(n);
            const table = new Uint32Array(p.slotTable);
            for (let s = 0; s < n; s++) {
                const gid = this.featureTable.idOf(p.slotNames[s]);
                slotGid[s] = gid;
                table[s * 8 + 3] = gid;
                if (gid === NO_FEATURE) continue;
                const packed = pageIndex * SLOT_PACK + s;
                const list = slotsByGid.get(gid);
                if (list) list.push(packed);
                else slotsByGid.set(gid, [packed]);
            }
            return {
                gpu: null, slotCount: n, slotGid, slotDraw: p.slotDraw,
                visible: new Uint8Array(n), visibleVersion: 0,
                extrasBytes: p.extrasBytes, extrasOffsets: p.extrasOffsets,
                _prevVisible: new Uint8Array(n),   // scratch: last frame's visible, compared in update()
            };
        });
        return { handle: null, gpuBytes: 0, pages, slotsByGid };
    }

    // The onTileLoaded record of a tile now on the GPU (numbers only: no part of the payload is kept). A throwing
    // callback is logged; the tile stays loaded.
    _reportLoaded(node, payload, tile, uploadMs) {
        const t = payload.timing || {};
        const record = { uri: node.uri, fetchMs: t.fetchMs ?? null, parseMs: t.parseMs ?? null, decodeMs: t.decodeMs ?? null, uploadMs,
            gpuBytes: tile.gpuBytes, pages: tile.pages.length, slots: tile.pages.reduce((n, page) => n + page.slotCount, 0) };
        try {
            this.onTileLoaded(record);
        } catch (e) {
            console.warn('[GpuTileStore] onTileLoaded failed:', e);
        }
    }

    _reportUnsupported(reason) {
        if (this._unsupportedGeneration === this._generation) return;
        this._unsupportedGeneration = this._generation;
        if (this.onUnsupported) this.onUnsupported(reason);
    }

    /** LOADED nodes (a fresh array). */
    loadedTiles() {
        const out = [];
        for (const node of this._allNodes) if (node.loadState === LOADED) out.push(node);
        return out;
    }

    /** Properties (glTF node extras) of the feature's first slot visible this frame, or null. */
    propsFor(name) {
        const gid = this.featureTable.idOf(name);
        if (gid === NO_FEATURE) return null;
        for (const node of this._allNodes) {
            if (node.loadState !== LOADED) continue;
            const packed = node.tile.slotsByGid.get(gid);
            if (!packed) continue;
            for (const p of packed) {
                const pageIndex = Math.floor(p / SLOT_PACK);
                const page = node.tile.pages[pageIndex], slot = p - pageIndex * SLOT_PACK;
                if (!page.visible[slot]) continue;
                const o = page.extrasOffsets;
                this._utf8 ??= new TextDecoder();
                return JSON.parse(this._utf8.decode(page.extrasBytes.subarray(o[slot], o[slot + 1])));
            }
        }
        return null;
    }

    // ----- Eviction -----------------------------------------------------------

    _evict() {
        // _protectedUris holds tile ids as features.json writes them ("2/2/2/2"); a node's uri may add an extension and
        // a folder ("3dtiles/2/2/2/2.glb"). Protection is decided per node.
        const protectedNodes = new Set();
        for (const uri of this._protectedUris) {
            const node = this.nodeByUri.get(uri);
            if (node) protectedNodes.add(node);
        }

        // Pass 0: when spatial filter is active, immediately unload tiles
        // outside the selection to free GPU memory for large datasets.
        if (this._spatialFilter) {
            for (const node of this._allNodes) {
                if (node.loadState !== LOADED) continue;
                if (protectedNodes.has(node)) continue;
                if (!this._isTileInSelection(node.tileId)) {
                    this._unloadNode(node);
                }
            }
        }

        // Pass 1: unload stale tiles NOT protected by active transitions
        for (const node of this._allNodes) {
            if (node.loadState !== LOADED) continue;
            // Never evict tiles needed for active display or pending transition
            if (protectedNodes.has(node)) continue;
            if (this._frameNumber - node.lastUsedFrame > STALE_FRAMES) {
                this._unloadNode(node);
            }
        }

        // Pass 2: LRU evict if over GPU budget (still respects protection)
        let total = 0;
        const loaded = [];
        for (const node of this._allNodes) {
            if (node.loadState === LOADED) {
                total += node.gpuBytes;
                loaded.push(node);
            }
        }
        const maxBytes = this.maxGpuMB * 1024 * 1024;
        if (total <= maxBytes) return;

        // Evict UNPROTECTED tiles (LRU first) until under budget; anything unprotected
        // is expendable — even if it was shown this frame. Protected tiles are never
        // evicted: when they alone pass the budget (admitted on an estimate, or kept as
        // a feature's shown zoom) the total stays over it, and the next frame's
        // admission, billing real sizes, drops what no longer fits.
        loaded
            .filter(n => !protectedNodes.has(n))
            .sort((a, b) => a.lastUsedFrame - b.lastUsedFrame)
            .forEach(node => {
                if (total <= maxBytes) return;
                total -= node.gpuBytes;
                this._unloadNode(node);
            });
    }

    _unloadNode(node) {
        const tile = node.tile;
        node.tile = null;
        if (node.gpuBytes > 0) node.lastGpuBytes = node.gpuBytes;
        node.gpuBytes = 0;
        node.loadState = UNLOADED;
        this._dirty = true;   // scene changed → repaint
        if (!tile) return;
        // Its slots shown this frame are no longer on screen.
        for (const page of tile.pages) {
            const visible = page.visible;
            for (let s = 0; s < visible.length; s++) this.visibleCount -= visible[s];
        }
        this.sink.removeTile(tile.handle);
    }

    _recalcStats() {
        let total = 0, count = 0;
        for (const node of this._allNodes) {
            if (node.loadState === LOADED) { total += node.gpuBytes; count++; }
        }
        this.loadedCount = count;
        this.gpuMB = (total / (1024 * 1024)).toFixed(1);
    }
}
