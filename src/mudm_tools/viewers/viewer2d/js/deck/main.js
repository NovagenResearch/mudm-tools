// viewer2d/js/deck/main.js
//
// The 2D viewer drawn with deck.gl (WebGL2) in place of Leaflet and Leaflet.VectorGrid. It shows what
// ../main.js shows and reads the same descriptor through the same modules: the panels, the descriptor
// loader, the facet store rules, the OME-Zarr store reader and the loading counter are imported from the
// Leaflet viewer's folder unchanged. Only the map itself is written again here.
//
// The frame is Leaflet's (tiles.mjs): one world unit is one screen pixel at zoom 0, y grows downwards, and
// the view zoom is the Leaflet zoom, so every zoom of a descriptor is used as it is.
//
// Vector tiles are parsed in a worker and drawn by one deck.gl layer per tile. deck.gl 9.4 places the
// features of a vector tile on a web-mercator world only; the sub layer here gets the tile's own box as its
// model matrix instead (visgl/deck.gl#9355, #10265). With a deck.gl release that does this itself, the
// `modelMatrix` and `coordinateOrigin` lines of _vectorSubLayer go.

import { LayerPanel } from '../LayerPanel.js';
import { InfoPanel } from '../InfoPanel.js';
import { PropertiesPanel } from '../PropertiesPanel.js';
import { activeCarrier, channelsOf, dataMaxZoom, frameSizeFromBounds, loadDescriptor } from '../descriptor.js';
import { ChunkCache, openStore } from '../ZarrStore.js';
import { displayWindow, windowRange } from '../ZarrImage.js';
import { decompress } from '../vendor/fzstd.mjs';
import { TileLoadCounter } from '../TileLoadCounter.mjs';
import { LoadingIndicator } from '../LoadingIndicator.js';
import { POINT_RADIUS, pointRadius, startsHidden } from '../PointDensity.mjs';
import { longStores, primaryStore, furtherStores, rampMax, latestOnly } from '../FacetStores.mjs';
import { imageBox, tileBox, tileIndices, padBox, fitZoom, limitCenter, tileUrl, scaleBar } from './tiles.mjs';
import * as S from './style.mjs';
import { layerKeys, ownProperties } from './mvtKeys.mjs';
import { TileFeaturesLayer } from './featureLayer.js';
import { compactNumeric, numericOf, tileBytes } from './numericProps.mjs';
import { facetLongMap, facetStoreNames, facetWideMap, facetPrefetchAll, withFacets } from './facets.js';
import { STORE_TILE, loadStoreTile, storeShade, tileImage, storeValueAt } from './zarrTiles.js';
import { hasWebGL2, noWebGL2Note } from './webgl.mjs';
import { closeColorPicker, toggleColorPicker } from '../ColorPicker.js';
import {
    cardGoes, fromOtherSource, planeLayers, planePath, planeTilesWanted, readPlanes, scaledProps, zoomRange,
} from './planes.mjs';

const D = globalThis.deck;
const BASE_URL = '';
const PARAMS = new URLSearchParams(location.search);
const DEBUG = PARAMS.has('debug');
// The vector tile parser's worker, served with the viewer (the library's default is a CDN address).
const MVT_WORKER = new URL('js/vendor/loaders.gl-mvt-worker.js', document.baseURI).href;

const mapEl = document.getElementById('map');

let deckgl;
let view = { target: [128, 128], zoom: 0, minZoom: 0, maxZoom: 10 };
let panBox = null;             // the view stays inside it (the data and a margin)
// Two ids. `frame.id` names the dataset drawn: layer ids and tile, store and facet addresses are made from it.
// `currentDatasetId` names the dataset asked for: the selector's guard and the latest-only guards read it.
let metadata = null;
let currentDatasetId = null;   // the dataset asked for last; after a failed load, the one drawn again
let loads = 0;                 // numbers every loadDataset; no number is used twice
let datasetLoad = 0;           // the load asked for last: a load that is no longer it drops its results
let frame = null;              // the dataset drawn, set by loadDataset: its id, its load and its numbers
const hiddenLayers = new Set();
const hoverListeners = [];     // LayerPanel's fallback gene list listens to hovers

// What the style rules read (style.mjs). The accessors keep this one object; a change bumps a version below.
const env = {
    hidden: hiddenLayers, filterValue: '', colors: null, defaultRgb: [136, 136, 136], hiddenCats: null,
    catOf: null, pointRadius: POINT_RADIUS.initial, expr: null, hoverLine: null,
};
let filterVersion = 0;         // which features are drawn
let colorVersion = 0;          // their colours
let lineVersion = 0;           // outline widths and the hovered line
const FILTER = new D.DataFilterExtension({ filterSize: 1 });

// ---------------------------------------------------------------------------------------------------------
// Tile loading indicator. Every counted tile request adds one outstanding tile until it settles; a dataset
// switch starts a new generation, so a request of the previous dataset no longer counts.
const _tileCounter = new TileLoadCounter();
const _tileIndicator = new LoadingIndicator(document.getElementById('tile-loading'));
window._tileLoadCounter = _tileCounter;      // for the Playwright gate
window._tileLoadIndicator = _tileIndicator;
let _requested = 0, _resolved = 0, _generation = 0, _navigating = false;
function _pushLoading() {
    const outstanding = Math.max(0, _requested - _resolved);
    if (outstanding === 0) { _requested = 0; _resolved = 0; }
    _tileIndicator.update(_tileCounter.setOutstanding(outstanding, _navigating));
}
function _resetLoading() {
    _generation++; _requested = 0; _resolved = 0;
    _tileIndicator.update(_tileCounter.reset());
}
function _counted(promise) {
    const generation = _generation;
    _requested++; _pushLoading();
    const settle = () => { if (generation === _generation) { _resolved++; _pushLoading(); } };
    promise.then(settle, settle);
    return promise;
}

// ---------------------------------------------------------------------------------------------------------
// Tiles: a `{z}/{x}/{y}` template, or a PMTiles archive (one file, read by HTTP byte ranges).
function _isArchive(url) { return /\.pmtiles(\?|$)/.test(url); }
const _archives = new Map();
function _archiveFor(url) {
    let a = _archives.get(url);
    if (!a) { a = new globalThis.pmtiles.PMTiles(url); _archives.set(url, a); }
    return a;
}
// The bytes of one tile as a Blob or an ArrayBuffer; null for a tile that is not there or was dropped.
async function _tileBytes(url, x, y, z, signal, as) {
    try {
        if (_isArchive(url)) {
            const r = await _archiveFor(url).getZxy(z, x, y, signal);
            if (!r || !r.data) return null;
            return as === 'blob' ? new Blob([r.data]) : r.data;
        }
        const resp = await fetch(tileUrl(url, x, y, z), { signal });
        if (!resp.ok) return null;
        return as === 'blob' ? resp.blob() : resp.arrayBuffer();
    } catch (e) {
        if (!(signal && signal.aborted)) console.warn('Tile ' + z + '/' + x + '/' + y + ' of ' + url + ' could not be read:', e);
        return null;
    }
}
async function _imageTile(url, index, signal, premultiply) {
    const blob = await _tileBytes(url, index.x, index.y, index.z, signal, 'blob');
    if (!blob || (signal && signal.aborted)) return null;
    try {
        return await createImageBitmap(blob, premultiply ? {} : { premultiplyAlpha: 'none' });
    } catch (e) {
        return null;   // not an image: the tile stays empty
    }
}
async function _vectorTile(src, ctx) {
    const { x, y, z } = ctx.loadOptions.mvt.tileIndex;
    const bytes = await _tileBytes(src, x, y, z, ctx.signal, 'buffer');
    if (!bytes || bytes.byteLength === 0 || (ctx.signal && ctx.signal.aborted)) return null;
    const keys = layerKeys(bytes);   // before parsing: the parser may hand the bytes to its worker
    const content = await globalThis.loaders.parse(bytes, ctx.loaders || ctx.layer.props.loaders, ctx.loadOptions);
    if (content && typeof content === 'object') {
        _tileKeys.set(content, keys);
        // Numeric properties that drawing does not read: one value per feature, not per vertex (numericProps.mjs).
        for (const kind of GEOMETRY_KINDS) {
            const moved = content[kind] && compactNumeric(content[kind]);
            if (moved) _tileNumeric.set(content[kind], moved);
        }
        content.byteLength = tileBytes(content, (group) => _tileNumeric.get(group));   // what the tile cache counts
    }
    return content;
}
const GEOMETRY_KINDS = ['points', 'lines', 'polygons'];
const _tileNumeric = new WeakMap();   // per geometry group of a parsed tile
// Per parsed tile, the property names each of its layers defines: the binary format reads a numeric property
// a feature does not have as 0 (mvtKeys.mjs).
const _tileKeys = new WeakMap();

// Which tiles a layer asks for is Leaflet's rule (tiles.mjs), given to deck.gl as its tileset class. One class
// per set of options, kept: a layer's class must not change while the layer lives.
const _tilesets = new Map();
function _tileset(opts) {
    const key = JSON.stringify(opts);
    let cls = _tilesets.get(key);
    if (!cls) {
        cls = class extends D._Tileset2D {
            getTileIndices({ viewport }) {
                const zoom = Array.isArray(viewport.zoom) ? viewport.zoom[0] : viewport.zoom;
                return tileIndices(viewport.getBounds(), zoom, opts);
            }
            getTileMetadata({ x, y, z }) { return { bbox: tileBox(x, y, z, opts.tileSize) }; }
            getTileZoom(index) { return index.z; }
            getParentIndex({ x, y, z }) { return { x: Math.floor(x / 2), y: Math.floor(y / 2), z: z - 1 }; }
        };
        _tilesets.set(key, cls);
    }
    return cls;
}

// ---------------------------------------------------------------------------------------------------------
// The descriptor's raster, as ../main.js reads it.
// Sizes and zooms come from the carrier drawn: its single tile raster, else its default channel. A dataset
// without a raster is sized by its bounds and vector layers.
function _rasterOf(m, carrier = _carrier) {
    if (carrier !== 'store' && m && m.raster) return m.raster;
    const sizeFromBounds = frameSizeFromBounds(m && m.bounds_um, m && m.um_per_px);
    let mz = 0;
    (((m && m.vectors && m.vectors.layers) || [])).forEach((l) => { mz = Math.max(mz, l.max_zoom || 0); });
    const rs = channelsOf(m, carrier);
    const dflt = rs.find((r) => r.is_default) || rs[0];
    if (dflt) {
        return { image_size_px: dflt.image_size_px || sizeFromBounds, max_zoom: (dflt.max_zoom != null ? dflt.max_zoom : mz),
                 tile_size: dflt.tile_size || 256, path: dflt.path };
    }
    return { image_size_px: sizeFromBounds, max_zoom: mz, tile_size: 256, path: null };
}
// A raster-only dataset may be zoomed this many levels past its finest tiles.
const OVERZOOM = 3;
// Vector layers whose min_zoom exceeds their max_zoom are placeholders: no tiles, no zoom limit.
function _realLayers(m) {
    return (((m && m.vectors && m.vectors.layers) || [])).filter((l) => !(l.min_zoom > l.max_zoom));
}
function _sliceTok(z) { return 'z' + String(z != null ? z : _curZ).padStart(3, '0'); }
function _rasterUrl(id, m, ci, z) {
    if (m && m.rasters && m.rasters.length) {
        ci = ci | 0; if (ci < 0 || ci >= m.rasters.length) ci = 0;
        return `${BASE_URL}/tiles2d/${id}/` + m.rasters[ci].path.replace('{d}', _sliceTok(z));
    }
    return `${BASE_URL}/tiles2d/${id}/raster/{z}/{x}/{y}.png`;
}
function _vectorUrl(id, m) {
    const p = (m && m.vectors && m.vectors.path) || 'vectors/{z}/{x}/{y}.pbf';
    return `${BASE_URL}/tiles2d/${id}/` + (p.indexOf('{d}') >= 0 ? p.replace('{d}', _sliceTok()) : p);
}
// The per-plane source at the slider's plane (planes.mjs).
function _planesUrl(id, path) { return `${BASE_URL}/tiles2d/${id}/` + planePath(path, _sliceTok()); }
// The real layers of both vector sources: the page's zoom limits count them all.
function _zoomLayers(m) {
    return _realLayers(m).concat(frame && frame.planes ? frame.planes.layers : []);
}

// ---------------------------------------------------------------------------------------------------------
// Channels: every checked channel is its own layer (tiles, or an OME-Zarr store's painted tiles), tinted and
// screen-blended over the others, so several channels read as one additive overlay.
const _TINTS = ['#ffffff', '#00ffff', '#ff00ff', '#ffff00', '#00ff00', '#ff0000', '#0000ff'];
let _carrier = null;           // the carrier on show: 'tiles', 'store' or null
const _rasterAsked = PARAMS.get('raster');   // `?raster=tiles` or `?raster=store`
let _stack = null;             // { id, m } of the dataset whose channels are on show
let _chans = [];               // per channel: { on, color, opacity 0-100, asset, store, window, shade }
let _rasterOpts = null;        // the raster drawn: { tileSize, maxZoom, extent }
let _single = null;            // a single tile image: { url }
let _rasterHidden = false;     // the layer panel's image toggle
let _curZ = 0;                 // the slice the slider is on
let _shownZ = 0;               // the slice drawn; it follows _curZ once that slice's tiles are in
const _MAX_STORE_CHANNELS = 6;
function _isStack(m) { return !!(m && m.depth && m.rasters); }
function _usesChannels(m) {
    if (_carrier === 'store') return true;
    return _carrier === 'tiles' && (_isStack(m) || channelsOf(m, 'tiles').length > 1);
}
function _hexColor(v) {
    const m = /^#?([0-9a-f]{6})$/i.exec(typeof v === 'string' ? v.trim() : '');
    return m ? '#' + m[1].toLowerCase() : null;
}
function _rasterCacheMiB() {
    const mib = Number(PARAMS.get('rasterCache'));   // ?rasterCache=<MiB>
    return Number.isFinite(mib) && mib > 0 ? mib : 256;
}
const _chunkCache = new ChunkCache(_rasterCacheMiB() * 1024 * 1024);
const _stores = new Map();     // store URL -> Promise of the opened store; an opening that fails is forgotten
function _storeUrl(id, href) {
    return href.charAt(0) === '/' ? BASE_URL + href : `${BASE_URL}/tiles2d/${id}/${href}`;
}
function _storeFor(id, href) {
    const url = _storeUrl(id, href);
    let opened = _stores.get(url);
    if (!opened) {
        const m = metadata;
        const asset = channelsOf(m, 'store').find((r) => r.href === href);
        const slices = m.depth && m.depth.slice_count != null ? m.depth.slice_count : null;
        opened = openStore(url, asset, slices, {
            fetch: (u, init) => fetch(u, init), zstd: decompress, cache: _chunkCache,
            log: (line) => { console.warn('OME-Zarr store ' + url + ': ' + line); },
        });
        _stores.set(url, opened);
        opened.catch(() => { if (_stores.get(url) === opened) _stores.delete(url); });
    }
    return opened;
}
// A store tile with a chunk that could not be read is painted with the fill value. Said once per store and
// raster build, in the console and under the image toggle.
const _chunkFailures = new Set();
function _sayChunkFailure(datasetId, href, error, build) {
    if (build !== _rasterBuilds || _chunkFailures.has(href)) return;
    _chunkFailures.add(href);
    const first = (error && error.message) || String(error);
    console.warn(`Dataset ${datasetId}: the OME-Zarr store ${href}: some chunks could not be read and are drawn as the fill value (first: ${first})`);
    LayerPanel.rasterNote(`The OME-Zarr store ${href}: some chunks could not be read and are drawn as the fill value (first: ${first})`);
}
// The slice a channel draws: `z`, or 0 for a store without a slice axis and for a dataset without slices.
function _chSlice(c, z) {
    if (c.store) return c.store.table.sliceAxis === null ? 0 : z;
    return z;
}

// Slice steps are double-buffered. The layers of the slice on show stay while the target slice's layers
// load unseen (drawn black, which adds nothing under screen blending); once every checked channel has its
// tiles, all channels change in one frame. The neighbours of the slice on show are loaded ahead the same way,
// so the next step is usually there already. A newer step replaces the one pending.
const _SLICE_FALLBACK_MS = 2000;     // the tiles never come when a request hangs: change anyway
const _PREFETCH_SPAN = 1;            // slices each side of the one on show
const _PREFETCH_MAX_CHANNELS = 4;    // with more checked channels than this, nothing is loaded ahead
const _ready = new Set();            // `<channel>:<slice>` of the channel layers whose view is loaded
const _pending = new Map();          // `<channel>:<slice>` -> tile requests in flight
let _sliceTimer = null;
function _wantedSlices() {
    const out = [{ z: _shownZ, ahead: false }];
    if (_curZ !== _shownZ) { out.push({ z: _curZ, ahead: false }); return out; }
    const on = _chans.filter((c) => c.on).length;
    if (_carrier === 'tiles' && _stack && _stack.m.depth && on && on <= _PREFETCH_MAX_CHANNELS) {
        const last = (_stack.m.depth.slice_count || 1) - 1;
        for (let d = -_PREFETCH_SPAN; d <= _PREFETCH_SPAN; d++) {
            if (d && _shownZ + d >= 0 && _shownZ + d <= last) out.push({ z: _shownZ + d, ahead: true });
        }
    }
    return out;
}
function _track(key, ahead, promise) {
    _pending.set(key, (_pending.get(key) || 0) + 1);
    const settle = () => { _pending.set(key, Math.max(0, (_pending.get(key) || 1) - 1)); _landIfReady(); };
    promise.then(settle, settle);
    return ahead ? promise : _counted(promise);
}
function _land() {
    clearTimeout(_sliceTimer); _sliceTimer = null;
    if (_shownZ === _curZ) return;
    _shownZ = _curZ;
    render();
}
function _landIfReady() {
    if (_shownZ === _curZ) return;
    const waiting = _chans.some((c, i) => c.on && !(_ready.has(i + ':' + _curZ) && !_pending.get(i + ':' + _curZ)));
    if (!waiting || _rasterHidden) _land();
}
function _stepSlice() {
    clearTimeout(_sliceTimer); _sliceTimer = null;
    if (_shownZ !== _curZ) _sliceTimer = setTimeout(_land, _SLICE_FALLBACK_MS);
    render();           // the target slice's layers, and the vector tiles of the target slice
    _landIfReady();     // a slice loaded ahead is there already
}

// Screen blending: source + destination - source x destination. The canvas keeps its alpha, so the channels
// are screened over the page behind it too, and a tile's black margin past the image's edge leaves no mark.
const SCREEN = {
    blend: true, blendColorOperation: 'add', blendColorSrcFactor: 'one-minus-dst', blendColorDstFactor: 'one',
    blendAlphaOperation: 'add', blendAlphaSrcFactor: 'zero', blendAlphaDstFactor: 'one',
    depthCompare: 'always', depthWriteEnabled: false,
};
const FLAT = { depthCompare: 'always', depthWriteEnabled: false };
// Store pixels stay sharp when the view enlarges them past the finest level.
const PIXELATED = { minFilter: 'linear', magFilter: 'nearest' };

function _bitmapBounds(b) { return [b.left, b.bottom, b.right, b.top]; }

function _channelLayer(i, z, shown, ahead) {
    const c = _chans[i];
    const key = i + ':' + z;
    // Opacity is folded into the tint: under screen blending a darker source is a fainter one. A slice that
    // is loading unseen is black.
    const k = shown ? c.opacity / 100 : 0;
    const tint = (S.rgb(c.color) || [255, 255, 255]).map((v) => Math.round(v * k));
    const common = {
        id: `ch-${_stack.id}-${_carrier}-${i}-${_sliceTok(_chSlice(c, z))}`,
        visible: !_rasterHidden,
        refinementStrategy: 'no-overlap',
        onViewportLoad: () => { _ready.add(key); _landIfReady(); },
        updateTriggers: { renderSubLayers: [tint.join(), c.shade] },
    };
    if (_carrier === 'store') {
        const table = c.store.table, href = c.asset.href, build = _rasterBuilds, datasetId = _stack.id;
        const slice = _chSlice(c, z);
        return new D.TileLayer(Object.assign(common, {
            TilesetClass: _tileset({ tileSize: STORE_TILE, minZoom: 0, maxZoom: table.maxZoom,
                                     minNativeZoom: table.minZoom, extent: _rasterOpts.extent }),
            tileSize: STORE_TILE, minZoom: 0, maxZoom: table.maxZoom,
            getTileData: ({ index, signal }) => _track(key, ahead,
                loadStoreTile(c.store, c.asset.channel_index, slice, index, signal).then((content) => {
                    if (content && content.failure) _sayChunkFailure(datasetId, href, content.failure, build);
                    return content;
                })),
            renderSubLayers: (p) => p.data && new D.BitmapLayer({
                id: p.id, image: tileImage(p.data, c.shade), bounds: _bitmapBounds(p.tile.bbox),
                tintColor: tint, parameters: SCREEN, textureParameters: PIXELATED,
            }),
        }));
    }
    const url = _rasterUrl(_stack.id, _stack.m, i, z);
    return new D.TileLayer(Object.assign(common, {
        TilesetClass: _tileset(_rasterOpts),
        tileSize: _rasterOpts.tileSize, minZoom: 0, maxZoom: _rasterOpts.maxZoom,
        getTileData: ({ index, signal }) => _track(key, ahead, _imageTile(url, index, signal, true)),
        renderSubLayers: (p) => p.data && new D.BitmapLayer({
            id: p.id, image: p.data, bounds: _bitmapBounds(p.tile.bbox), tintColor: tint, parameters: SCREEN,
        }),
    }));
}

function _rasterLayers() {
    const out = [];
    if (_single && _rasterOpts && frame) {
        const url = _single.url;
        out.push(new D.TileLayer({
            id: `raster-${frame.id}`,
            visible: !_rasterHidden,
            TilesetClass: _tileset(_rasterOpts),
            tileSize: _rasterOpts.tileSize, minZoom: 0, maxZoom: _rasterOpts.maxZoom,
            getTileData: ({ index, signal }) => _counted(_imageTile(url, index, signal, false)),
            renderSubLayers: (p) => p.data && new D.BitmapLayer({
                id: p.id, image: p.data, bounds: _bitmapBounds(p.tile.bbox), parameters: FLAT,
            }),
        }));
    }
    if (_chans.length && _stack && _rasterOpts) {
        const slices = _wantedSlices();
        const wanted = new Set();
        // The channels are screened over black inside the image, whatever the page's colour.
        if (_chans.some((c) => c.on)) {
            const [x0, y0, x1, y1] = _rasterOpts.extent;
            out.push(new D.SolidPolygonLayer({
                id: `backdrop-${_stack.id}`, visible: !_rasterHidden,
                data: [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]],
                getPolygon: (d) => d, getFillColor: [0, 0, 0, 255], parameters: FLAT,
            }));
        }
        _chans.forEach((c, i) => {
            if (!c.on) return;
            slices.forEach((s) => {
                wanted.add(i + ':' + s.z);
                out.push(_channelLayer(i, s.z, s.z === _shownZ, s.ahead));
            });
        });
        // A layer that is gone is no longer loaded.
        for (const key of _ready) { if (!wanted.has(key)) _ready.delete(key); }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// Vector tiles.
// The parsed tiles kept, in bytes of tile data. A tile in view is never dropped; the tiles of other zooms and
// of places just left are, oldest first, once the total passes this. A kept tile also holds its drawing
// buffers, about twice its data again.
const VECTOR_CACHE_BYTES = 128 * 1024 * 1024;
const UNKNOWN_LAYER = { id: '', type: 'polygon', min_zoom: 0, rgb: S.DEFAULT_RGB, name: '' };
// A feature's layer definition. `source` is 'plain' (the default) or 'plane': a layer read from the per-plane
// source has the plain layer's definition with the per-plane layer's zoom range.
function _defOf(properties, source) {
    const byId = source === 'plane' ? frame.planeById : frame.byId;
    return byId[properties.layerName] || byId[properties.layer_type] || UNKNOWN_LAYER;
}
// A picked feature's properties as the hover panel shows them: the tile's own, without the parser's layer tag.
function _pickedProps(info) {
    const src = info && info.object && info.object.properties;
    if (!src) return null;
    const content = info.tile && info.tile.content;
    const keys = content && _tileKeys.get(content);
    // The numeric properties kept per feature come back first, so the panel lists them as the tile has them.
    let all = src;
    if (content && info.index >= 0) {
        for (const kind of GEOMETRY_KINDS) {
            const more = content[kind] && numericOf(_tileNumeric.get(content[kind]), info.index);
            if (more) { all = Object.assign({}, src, more); break; }
        }
    }
    const p = Object.assign({}, ownProperties(all, keys && keys.get(src.layerName)));
    if (p.layer_type == null && p.layerName != null) p.layer_type = p.layerName;
    delete p.layerName;
    return p;
}
function _facetSelection() {
    return { metadata, datasetId: frame.id, gene: _selGene, store: _selStore,
             values: env.expr ? env.expr.values : null, valuesOf: _valuesOf, debug: DEBUG };
}
function _setHoverLine(next) {
    const a = env.hoverLine, same = (!a && !next) || (a && next && a.layer === next.layer && String(a.featureId) === String(next.featureId));
    if (same) return;
    env.hoverLine = next;
    lineVersion++;
    render();
}
// The property card: the feature's properties with the facet values, and the tags its layer scales shown scaled.
function _cardProps(props, def) {
    return scaledProps(withFacets(props, _facetSelection()), def.tag_scales);
}
// The layer ids of the hover card and of the pinned card on show (null: none), for _dropPlaneCards.
let _hoverCardLayer = null, _pinCardLayer = null;
function _onHover(info, source) {
    const props = _pickedProps(info);
    if (!props) {
        _hoverCardLayer = null;
        InfoPanel.clear();
        _setHoverLine(null);
        return;
    }
    const def = _defOf(info.object.properties, source);
    _hoverCardLayer = def.id;
    InfoPanel.show(_cardProps(props, def), def);
    // Every part of a line feature lights up together: the tiler splits a line into parts that share a feature_id.
    _setHoverLine(def.type === 'line' && props.feature_id != null ? { layer: def.id, featureId: props.feature_id } : null);
    hoverListeners.forEach((cb) => cb({ layer: { properties: props } }));
}
function _onClick(info, source) {
    const props = _pickedProps(info);
    if (!props) return;
    const def = _defOf(info.object.properties, source);
    _pinCardLayer = def.id;
    InfoPanel.pin(_cardProps(props, def), def);
}
// A hover card or a pinned card of a feature of a layer that is on This plane, before or after a change of mode
// or plane, is removed: the feature is no longer drawn, or is drawn from another plane. Cards of the plain
// source's features that stay drawn are kept. `before` and `after` are Sets of the layer ids on This plane.
function _dropPlaneCards(before, after) {
    if (cardGoes(_hoverCardLayer, before, after)) {
        _hoverCardLayer = null;
        InfoPanel.clear();
        _setHoverLine(null);
    }
    // The panel keeps a pin until it is clicked; its own "Click to unpin" line says whether one is on show.
    const info = document.getElementById('info-content');
    const pinned = !!info && info.textContent.includes('Click to unpin');
    if (!pinned) _pinCardLayer = null;
    else if (cardGoes(_pinCardLayer, before, after)) {
        _pinCardLayer = null;
        InfoPanel.unpin();
        _setHoverLine(null);
    }
}
// The hovered polygon is tinted in its layer colour, in every tile it lies in. Points and lines are not.
function _highlightColor(info, source) {
    const src = info && info.object && info.object.properties;
    const def = src ? _defOf(src, source) : null;
    if (!def || def.type !== 'polygon') return [0, 0, 0, 0];
    return [def.rgb[0], def.rgb[1], def.rgb[2], 115];
}
// The pointer handlers of each source's layer, made once so that a redraw hands deck.gl the same functions.
const _PICK = {};
for (const source of ['plain', 'plane']) {
    _PICK[source] = {
        onHover: (info) => _onHover(info, source), onClick: (info) => _onClick(info, source),
        highlightColor: (info) => _highlightColor(info, source),
        renderSubLayers: (p) => _vectorSubLayer(p, source),
    };
}

// `source`: 'plain' or 'plane'. A feature of a layer the other source draws is left out (planes.mjs).
function _vectorSubLayer(p, source) {
    // A tile that is not there (a sparse pyramid) is an empty layer: deck.gl wants a layer for every tile.
    if (!p.data) return new D.GeoJsonLayer({ id: p.id, data: [] });
    const z = p.tile.index.z, b = p.tile.bbox;
    const thisPlane = frame.planes ? frame.planes.thisPlane : null;
    return new TileFeaturesLayer(Object.assign({}, p, {
        // The tile's features are in tile coordinates (0..1): place them on the tile's own box.
        modelMatrix: [b.right - b.left, 0, 0, 0, 0, b.bottom - b.top, 0, 0, 0, 0, 1, 0, b.left, b.top, 0, 1],
        coordinateOrigin: [0, 0, 0],
        stroked: true, filled: true, pointType: 'circle',
        lineWidthUnits: 'pixels', pointRadiusUnits: 'pixels',
        getPointRadius: 1, pointRadiusScale: env.pointRadius,   // the slider moves one number, not every point
        getFillColor: (f) => S.fillColor(f.properties, _defOf(f.properties, source), z, env),
        getLineColor: (f) => S.lineColor(f.properties, _defOf(f.properties, source), z, env),
        getLineWidth: (f) => S.lineWidth(f.properties, _defOf(f.properties, source), env),
        getFilterValue: (f) => {
            const def = _defOf(f.properties, source);
            return fromOtherSource(def.id, source, thisPlane) ? 0 : S.shown(f.properties, def, z, env);
        },
        filterRange: [0.5, 1.5],
        parameters: FLAT,
        updateTriggers: {
            getFillColor: [colorVersion],
            getLineColor: [colorVersion, lineVersion],
            getLineWidth: [colorVersion, lineVersion],
            getFilterValue: [filterVersion],
        },
    }));
}

// The loaded tiles of the plain source (the legacy inline expression layout reads them; its layer is a plain one).
const _vectorTiles = new Set();
const _NOOP = () => {};
// The per-plane source is read and drawn only while a layer is on This plane and on show (ticked, and not
// hidden by the page's own rule for a very dense layer).
function _planesShown() { return !!(frame && frame.planes && planeTilesWanted(frame.planes.thisPlane, hiddenLayers)); }
// The vector layer of a source: 'plain' (`vectors`) or 'plane' (`vectors_planes` at the slider's plane, while
// a layer is on This plane; a plane is a layer of its own, so the plane left goes with its tiles). Both count
// their tiles in the loading indicator and share the vector tile memory.
function _vectorLayer(source) {
    const plane = source === 'plane';
    const v = !frame ? null : (plane ? (_planesShown() ? frame.planes : null) : frame.vector);
    if (!v) return null;
    const src = plane ? _planesUrl(frame.id, v.path) : _vectorUrl(frame.id, metadata);
    const pick = _PICK[plane ? 'plane' : 'plain'];
    return new D.MVTLayer({
        id: plane ? `planes-${frame.id}-${_sliceTok()}` : `vector-${frame.id}`,
        // The address is only a name here (a new slice is a new name, so the tiles are loaded again): the
        // tiles are fetched by `fetch` below, from a template or an archive.
        data: src + '#{z}/{x}/{y}',
        TilesetClass: _tileset({ tileSize: 256, minZoom: v.minZoom, maxZoom: v.maxZoom, extent: v.extent }),
        // No `minZoom` here: deck.gl draws nothing while the view zoom is under it, unrounded, and the first
        // zoom of the tiles is reached half a step earlier (tileZoom in tiles.mjs rounds, as Leaflet does).
        tileSize: 256, maxZoom: v.maxZoom,
        binary: true,
        loadOptions: { mvt: { workerUrl: MVT_WORKER } },
        fetch: (url, ctx) => _counted(_vectorTile(src, ctx)),
        refinementStrategy: 'no-overlap',
        maxCacheByteSize: VECTOR_CACHE_BYTES / (_planesShown() ? 2 : 1),   // tiles out of view are dropped past this
        extensions: [FILTER],
        pickable: true, autoHighlight: true, uniqueIdProperty: 'cell_id', highlightColor: pick.highlightColor,
        onHover: pick.onHover, onClick: pick.onClick,
        onTileLoad: plane ? _NOOP : (tile) => { _vectorTiles.add(tile); },
        onTileUnload: plane ? _NOOP : (tile) => { _vectorTiles.delete(tile); },
        onTileError: (e) => { console.warn('A vector tile could not be read:', e); },
        renderSubLayers: pick.renderSubLayers,
        updateTriggers: { renderSubLayers: [filterVersion, colorVersion, lineVersion, env.pointRadius] },
    });
}

// The layers are rebuilt from the page's state and handed to deck.gl, which keeps what is unchanged. Asked
// for any number of times in one turn, it happens once, after the turn: a tile callback runs while deck.gl is
// updating its layers, and layers handed over then are dropped.
let _renderAsked = false;
function render() {
    if (_renderAsked) return;
    _renderAsked = true;
    queueMicrotask(_renderNow);
}
function _renderNow() {
    _renderAsked = false;
    if (!deckgl) return;
    const layers = _rasterLayers();
    for (const source of ['plain', 'plane']) {
        const vector = frame ? _vectorLayer(source) : null;
        if (vector) layers.push(vector);
    }
    deckgl.setProps({ layers });
}
// `what`: 'filter' (which features are drawn), 'color', or 'all'.
function restyle(what) {
    if (what !== 'color') filterVersion++;
    if (what !== 'filter') colorVersion++;
    render();
}

// ---------------------------------------------------------------------------------------------------------
// The view.
// `interaction` is deck.gl's interaction state, given only for a state deck.gl reported.
function _setView(next, interaction) {
    const w = mapEl.clientWidth, h = mapEl.clientHeight;
    const zoom = Math.min(view.maxZoom, Math.max(view.minZoom, next.zoom));
    // deck.gl reads the per-axis zoom before `zoom`, so a stale `zoomX`/`zoomY` would hide a changed `zoom`:
    // both always equal the zoom. deck.gl also compares the target it gets back with the one it gave, and a
    // different length makes it drop its own transition (a double click's), so the length is kept as it came.
    const target = next.target.slice();
    // A transition deck.gl starts ends on the limited state, and is interpolated over the target and the
    // zoom so that it does (its own interpolator may head elsewhere). Its steps lie between two allowed
    // states; a step whose target the page changed would be taken for a new view and end the transition.
    const starts = !!interaction && next.transitionDuration > 0;
    const step = !!interaction && !!interaction.inTransition && !starts;
    if (panBox && !step) { const c = limitCenter(target, zoom, w, h, panBox); target[0] = c[0]; target[1] = c[1]; }
    view = Object.assign({}, next, { target, zoom, zoomX: zoom, zoomY: zoom, minZoom: view.minZoom, maxZoom: view.maxZoom });
    if (starts) view.transitionInterpolator = new D.LinearInterpolator(['target', 'zoomX', 'zoomY']);
    deckgl.setProps({ viewState: view });
    _updateZoomUI();
    _updateScaleBar();
}
function _zoomBy(step) {
    _setView(Object.assign({}, view, {
        zoom: Math.round(view.zoom) + step, transitionDuration: 200,
        transitionInterpolator: new D.LinearInterpolator(['zoomX', 'zoomY']),
    }));
}
// The first view of a dataset: the data fitted and centred, zoom-out floored at the fit (muDM-min-zoom: it
// cannot reveal the empty margin of the square tile world), panning bound to the data and a margin, and the
// zoom capped at the available tiles, plus over-zoom when raster-only (muDM-cap-maxzoom).
function _firstView(dataBox, mapMaxZoom) {
    const fit = fitZoom(mapEl.clientWidth, mapEl.clientHeight, dataBox, mapMaxZoom);
    panBox = padBox(dataBox, 0.2);
    view = { target: [(dataBox[0] + dataBox[2]) / 2, (dataBox[1] + dataBox[3]) / 2], zoom: fit, minZoom: fit, maxZoom: mapMaxZoom };
    _setView(view);
}
// A stack opens framed at a whole zoom on its middle slice, and may be zoomed out two levels.
function _initStackView(m) {
    if (!m.depth || !_usesChannels(m)) return;
    const nat = Math.max(0, Math.round(view.minZoom));
    let dmax = _rasterOf(m).max_zoom || 0;
    const real = _zoomLayers(m);
    if (real.length) real.forEach((l) => { dmax = Math.max(dmax, l.max_zoom || 0); });
    else dmax += OVERZOOM;
    if (!dmax) dmax = nat;
    view = Object.assign({}, view, { minZoom: Math.max(0, nat - 2), maxZoom: dmax, zoom: Math.min(nat, dmax) });
    _setView(view);
    _curZ = _shownZ = Math.floor((m.depth.slice_count || 1) / 2);   // start mid-stack
    window.__curZ = _curZ;
}
// The layer panel's "Zoom z / max" line and the per-layer badges, greyed below a layer's first zoom.
function _updateZoomUI() {
    if (!metadata) return;
    const z = Math.round(view.zoom);
    const zmax = dataMaxZoom(_carrier ? _rasterOf(metadata).max_zoom : null, _zoomLayers(metadata));
    const readout = document.getElementById('zoom-readout');
    if (readout) readout.textContent = `Zoom ${z} / ${zmax}`;
    document.querySelectorAll('.layer-badge').forEach((b) => {
        const active = z >= parseInt(b.dataset.minZoom || '0', 10);
        b.style.opacity = active ? '1' : '0.4';
        b.style.color = active ? '#63b3ed' : '#718096';
    });
}
const _scaleEl = document.getElementById('scale-bar');
function _updateScaleBar() {
    if (!metadata || !_scaleEl) return;
    const bar = scaleBar(view.zoom, _rasterOf(metadata).max_zoom, metadata.um_per_px);
    _scaleEl.innerHTML =
        `<div style="width:${bar.px}px;border-bottom:2px solid #a0aec0;margin-bottom:2px;"></div>` +
        `<div style="text-align:center;font-size:0.75rem;color:#a0aec0;">${bar.um} µm</div>`;
}
// Cursor readout: column and row at full resolution, millimetres, with the store carrier the stored value of
// each channel that is on and, for a stack, the slice.
const _readoutEl = document.getElementById('coord-readout');
function _storedText(v, dtype) { return dtype === 'float32' ? v.toPrecision(4) : String(v); }
function _onPointerMove(e) {
    if (!metadata || !frame || !deckgl) return;
    const vp = deckgl.getViewports()[0];
    if (!vp) return;
    const rect = mapEl.getBoundingClientRect();
    const world = vp.unproject([e.clientX - rect.left, e.clientY - rect.top]);
    const k = 2 ** frame.rasterMaxZoom;
    const px = world[0] * k, py = world[1] * k, um = metadata.um_per_px;
    let t = Math.floor(px) + ', ' + Math.floor(py) + ' px · ' +
        (px * um / 1000).toFixed(2) + ', ' + (py * um / 1000).toFixed(2) + ' mm';
    if (_carrier === 'store') _chans.forEach((c, i) => {
        const v = c.on && c.store ? storeValueAt(c.store, c.asset.channel_index, _chSlice(c, _shownZ), px, py, view.zoom) : null;
        if (v) t += ' · ' + (c.asset.name != null ? c.asset.name : i) + ' ' + (v.exact ? '' : '~') +
            _storedText(v.value, c.store.table.dtype);
    });
    if (metadata.depth && metadata.depth.slice_count > 1) t += ' · slice ' + _shownZ;
    _readoutEl.textContent = t;
}

// ---------------------------------------------------------------------------------------------------------
// The channel rows and the slice slider (top left), for a dataset in channels mode.
function _el(tag, className, parent) {
    const e = document.createElement(tag);
    if (className) e.className = className;
    if (parent) parent.appendChild(e);
    return e;
}
const _channelSlot = document.getElementById('channel-control');
function _dropStack() {
    closeColorPicker();   // its swatch goes with the rows
    clearTimeout(_sliceTimer); _sliceTimer = null;
    _chans = []; _stack = null; _single = null; _rasterHidden = false;
    _ready.clear(); _pending.clear();
    _channelSlot.textContent = '';
}
// The channels that open. A store: its `is_default` channels, at most six, else its first. Tiles: the default
// channel, else the first; a stack opens on the nuclear 405 channel when present, else the first.
function _startChannels(m, rs) {
    if (_carrier === 'store') {
        const dflt = rs.map((r, i) => (r.is_default ? i : -1)).filter((i) => i >= 0);
        return dflt.length ? dflt.slice(0, _MAX_STORE_CHANNELS) : [0];
    }
    if (_isStack(m)) {
        const nuc = rs.findIndex((r) => String(r.id) === '405');
        return [nuc >= 0 ? nuc : 0];
    }
    const d = rs.findIndex((r) => r.is_default);
    return [d >= 0 ? d : 0];
}
function _initChannels(m, id, stores) {
    closeColorPicker();
    _channelSlot.textContent = '';
    _chans = []; _stack = null;
    if (!_usesChannels(m)) return;
    const rs = channelsOf(m, _carrier);
    const starts = _startChannels(m, rs);
    let rank = 0;
    _stack = { id, m };
    // Colours: the asset's, else the store's omero colour, else white for the first channel that opens and the
    // palette in order for the others.
    _chans = rs.map((r, i) => {
        const store = _carrier === 'store' ? stores.get(r.href) : null;
        const omero = store && store.omero ? store.omero[r.channel_index] : null;
        let color = _hexColor(r.color) || _hexColor(omero && omero.color);
        if (!color) color = i === starts[0] ? _TINTS[0] : _TINTS[1 + (rank++ % (_TINTS.length - 1))];
        const window = store ? displayWindow({ 'mudm:window': r.window }, omero, store.table.dtype) : null;
        return { on: starts.indexOf(i) >= 0, color, opacity: 100, asset: r, store, window,
                 shade: store ? storeShade(store, window) : null };
    });
    const box = _el('div', 'zslice-ctrl', _channelSlot);
    if (m.depth) {   // the slice slider: only with a slice axis
        const last = (m.depth.slice_count || 1) - 1;
        box.appendChild(document.createTextNode('Z '));
        const slider = _el('input', '', box);
        slider.id = 'z-sl'; slider.type = 'range'; slider.min = '0'; slider.max = String(last); slider.value = String(_curZ);
        slider.style.verticalAlign = 'middle';
        box.appendChild(document.createTextNode(' '));
        const label = _el('span', '', box);
        label.id = 'z-lab'; label.textContent = String(_curZ);
        slider.addEventListener('input', () => {
            if (id !== currentDatasetId) return;
            _curZ = +slider.value; window.__curZ = _curZ; label.textContent = slider.value;
            if (frame && frame.planes) _dropPlaneCards(frame.planes.thisPlane, frame.planes.thisPlane);
            _stepSlice();
        });
    }
    const limit = _el('div', 'ch-limit', box);   // says why a seventh store channel was refused
    limit.hidden = true;
    const rows = _el('div', 'ch-rows', box);
    _chans.forEach((c, i) => { _chWin(i, rows.appendChild(_chRow(rs[i], i))); });
}
let _chLimitTimer = null;
function _chLimit(row) {
    const box = row.closest('.zslice-ctrl');
    const limit = box && box.querySelector('.ch-limit');
    if (!limit) return;
    limit.textContent = 'At most six channels at once.';
    limit.hidden = false;
    clearTimeout(_chLimitTimer);
    _chLimitTimer = setTimeout(() => { limit.hidden = true; }, 3000);
}
// One row per channel: checkbox, colour swatch (click for the colours to choose from), name and opacity slider.
function _chRow(r, i) {
    const c = _chans[i];
    const live = () => _chans[i] === c;   // a removed row must not drive a later stack
    const row = _el('div', 'ch-row');
    row.dataset.ch = String(i);
    const on = _el('input', 'ch-on', row);
    on.type = 'checkbox'; on.checked = c.on;
    const sw = _el('span', 'ch-swatch', row);
    sw.title = 'Click to choose the colour';
    sw.style.background = c.color;
    const name = _el('span', 'ch-name', row);
    name.textContent = r.name != null ? r.name : String(i);   // descriptor text: never as HTML
    const desc = typeof r.description === 'string' ? r.description.trim() : '';
    if (desc) {
        row.title = desc;
        const chars = Array.from(desc);
        const note = _el('span', 'ch-desc', row);
        note.textContent = chars.length > 40 ? chars.slice(0, 39).join('') + '…' : desc;
    }
    const op = _el('input', 'ch-op', row);
    op.type = 'range'; op.min = '0'; op.max = '100'; op.value = String(c.opacity); op.title = 'Opacity';
    on.addEventListener('change', () => {
        if (!live()) return;
        if (on.checked && _carrier === 'store' && _chans.filter((o) => o.on).length >= _MAX_STORE_CHANNELS) {
            on.checked = false;
            _chLimit(row);
            return;
        }
        c.on = on.checked;
        _chWin(i, row);
        render();
        _landIfReady();   // the step in flight may have been waiting for this channel only
    });
    sw.addEventListener('click', () => {
        if (!live()) return;
        toggleColorPicker(sw, _TINTS, c.color, (color) => {
            if (!live()) return;
            c.color = color;
            sw.style.background = color;
            render();
        });
    });
    op.addEventListener('input', () => { if (live()) { c.opacity = +op.value; render(); } });
    return row;
}
// The window row under a store channel that is on: two sliders over the store's range, the window's two ends,
// and `auto`, back to the starting window. A drag repaints the tiles on show from the chunks they hold.
function _chWin(i, row) {
    const c = _chans[i], old = row.nextElementSibling;
    if (old && old.classList.contains('ch-window')) old.remove();
    if (_carrier !== 'store' || !c.on) return;
    const dtype = c.store.table.dtype, omero = (c.store.omero || [])[c.asset.channel_index];
    const start = displayWindow({ 'mudm:window': c.asset.window }, omero, dtype), r = windowRange(omero, dtype);
    const range = [Math.min(r[0], start[0]), Math.max(r[1], start[1])];
    const step = dtype === 'float32' ? (range[1] - range[0]) / 1000 || 1 : 1;
    const win = _el('div', 'ch-window');
    row.after(win);
    const lo = _el('input', 'ch-win', win), hi = _el('input', 'ch-win', win);
    const shown = _el('span', 'ch-win-val', win);
    const auto = _el('button', 'ch-auto', win);
    auto.type = 'button'; auto.textContent = 'auto'; auto.title = 'Back to the starting window';
    const show = (w) => {
        lo.value = String(w[0]); hi.value = String(w[1]);
        shown.textContent = _windowText(w[0], dtype) + ' – ' + _windowText(w[1], dtype);
    };
    const set = (w) => {
        if (_chans[i] !== c) return;
        c.window = w; c.shade = storeShade(c.store, w); show(w);
        render();
    };
    [lo, hi].forEach((s, k) => {
        s.type = 'range'; s.min = String(range[0]); s.max = String(range[1]); s.step = String(step);
        s.title = k ? 'Window high' : 'Window low';
        s.addEventListener('input', () => { set(_windowKept(+lo.value, +hi.value, k, range, step)); });
    });
    auto.addEventListener('click', () => { set(start); });
    show(c.window);
}
function _windowText(v, dtype) { return dtype === 'float32' ? v.toPrecision(4) : String(Math.round(v)); }
// The window after one slider moved (`moved`: 0 the low end, 1 the high end): `lo` stays at least a step below `hi`.
function _windowKept(lo, hi, moved, range, step) {
    if (hi - lo >= step) return [lo, hi];
    if (moved === 0) { lo = Math.max(range[0], hi - step); return [lo, Math.max(hi, lo + step)]; }
    hi = Math.min(range[1], lo + step);
    return [Math.min(lo, hi - step), hi];
}

// The image toggle of the layer panel: it hides or shows every raster layer; each channel keeps its opacity.
const _rasterHandle = {
    setOpacity(o) { _rasterHidden = !o; render(); _landIfReady(); },
};
// What the layer panel asks of the vector layer: restyle after a toggle or a filter change.
const _vectorHandle = {
    restyleAll() {
        env.filterValue = document.getElementById('gene-filter').value;
        env.hiddenCats = window._hiddenGeneCategories || null;
        env.catOf = window._geneCategoryMap || null;
        restyle(env.expr && env.expr.on ? 'all' : 'filter');
    },
    on(type, cb) { if (type === 'mouseover') hoverListeners.push(cb); },
};

// ---------------------------------------------------------------------------------------------------------
// The raster of the carrier on show: one plain layer for a single tile image, else the channel rows and a
// layer per channel that is on. A store is opened first; one that cannot be drawn is said so in the console and
// the layer panel, and gives way to the tiles when the dataset lists them. A carrier switch calls this again.
let _rasterBuilds = 0;
async function _buildRaster(datasetId) {
    const load = datasetLoad, build = ++_rasterBuilds, m = metadata;
    _chunkFailures.clear();
    try {
        let stores = null;
        if (_carrier === 'store') {
            const hrefs = Array.from(new Set(channelsOf(m, 'store').map((r) => r.href)));
            const opened = await Promise.allSettled(hrefs.map((href) => new Promise((resolve) => { resolve(_storeFor(datasetId, href)); })));
            if (load !== datasetLoad || build !== _rasterBuilds) return;
            stores = new Map();
            opened.forEach((o, k) => {
                if (o.status === 'fulfilled') { stores.set(hrefs[k], o.value); return; }
                const message = (o.reason && o.reason.message) || String(o.reason);
                console.warn(`Dataset ${datasetId}: the OME-Zarr store ${hrefs[k]} cannot be drawn: ${message}`);
                LayerPanel.rasterNote(`The OME-Zarr store ${hrefs[k]} cannot be drawn: ${message}`);
            });
            if (stores.size < hrefs.length) {
                stores = null;
                _carrier = activeCarrier(m, 'tiles') === 'tiles' ? 'tiles' : null;
                LayerPanel.markCarrier(_carrier);
            }
        }
        _rasterOpts = null; _single = null;
        if (_carrier) {
            const r = _rasterOf(m, _carrier);
            _rasterOpts = { tileSize: r.tile_size || 256, minZoom: 0, maxZoom: r.max_zoom, extent: imageBox(r.image_size_px, r.max_zoom) };
        }
        _initChannels(m, datasetId, stores);
        if (!_usesChannels(m) && _carrier === 'tiles') _single = { url: _rasterUrl(datasetId, m) };
        render();
        _updateZoomUI();
    } catch (e) {
        if (load !== datasetLoad || build !== _rasterBuilds) return;
        console.error(`Dataset ${datasetId}: the image could not be built:`, e);
    }
}
// The layer panel's `Pixels:` switch: the raster of the other carrier, built in place. The view, the slice, the
// vector layers, the overlay and the layer toggles stay; the channel rows and windows start afresh.
function _setCarrier(kind) {
    if (!frame || kind === _carrier || activeCarrier(metadata, kind) !== kind) return;
    const hidden = _rasterHidden, z = _curZ;
    _dropStack();
    _rasterHidden = hidden; _curZ = _shownZ = z;
    _carrier = kind;
    LayerPanel.markCarrier(kind);
    render();
    _buildRaster(frame.id);
}

// Under the row of each layer with a per-plane form: `All planes` (the plain source) or `This plane` (the
// per-plane source at the slider's plane). Every dataset load starts on All planes. A click on the panel of an
// earlier load does nothing.
function _planeSwitches(load) {
    if (!frame.planes) return;
    const rows = Array.from(document.getElementById('layer-toggles').querySelectorAll('.layer-toggle'));
    for (const layer of frame.planes.layers) {
        const row = rows.find((r) => r.dataset.layer === layer.id);
        if (!row) continue;
        const box = _el('div', 'plane-switch');
        box.dataset.layer = layer.id;
        box.setAttribute('role', 'group');
        box.setAttribute('aria-label', 'Planes of ' + layer.id);
        for (const [mode, text] of [['all', 'All planes'], ['plane', 'This plane']]) {
            const button = _el('button', '', box);
            button.type = 'button';
            button.dataset.mode = mode;
            button.textContent = text;
            button.setAttribute('aria-pressed', String(mode === 'all'));
            button.addEventListener('click', () => { if (load === datasetLoad) _setPlaneMode(layer.id, mode); });
        }
        row.after(box);
    }
}
function _setPlaneMode(id, mode) {
    const p = frame && frame.planes;
    if (!p || (mode === 'plane') === p.thisPlane.has(id)) return;
    const before = new Set(p.thisPlane);
    if (mode === 'plane') p.thisPlane.add(id); else p.thisPlane.delete(id);
    _dropPlaneCards(before, p.thisPlane);
    Array.from(document.querySelectorAll('#layer-toggles .plane-switch')).forEach((box) => {
        if (box.dataset.layer !== id) return;
        Array.from(box.querySelectorAll('button')).forEach((b) => { b.setAttribute('aria-pressed', String(b.dataset.mode === mode)); });
    });
    restyle('filter');   // which source draws the layer; the per-plane layer comes or goes with the redraw
}

// ---------------------------------------------------------------------------------------------------------
// Cell Expression: the cells of the facet layer filled by the selected name's value, read from the dataset's
// facet store and joined by cell_id. It is a second fill of the vector layer's own geometry, so switching it
// on asks for no tile.
const _exprLatest = latestOnly();   // the values of a selection are shown only while its load is the latest
let _selGene = '';                  // the selection: a name ...
let _selStore = null;               // ... of this store (null for a wide store and the inline layout)
let _valuesOf = null;               // { datasetId, store, name } of the values on show
let _geneFilterHandler = null;
function _dropExpression() {
    _exprLatest.next();
    env.expr = null; _selGene = ''; _selStore = null; _valuesOf = null;
}
function _geneMaxInline(g) {
    let mx = 1;
    if (!g) return mx;
    for (const tile of _vectorTiles) {
        const props = tile.content && tile.content.polygons && tile.content.polygons.properties;
        for (const p of (props || [])) {
            if (p && p.expression) { const v = S.geneCountInline(p.expression, g); if (v > mx) mx = v; }
        }
    }
    return mx;
}
function _setupExpression(datasetId) {
    _dropExpression();
    // The store dropdowns belong to one dataset: drop the previous dataset's, and its listener on the gene filter.
    const panel = document.getElementById('layer-panel');
    if (panel) panel.querySelectorAll('.facet-store-control').forEach((el) => { el.remove(); });
    const gf = document.getElementById('gene-filter');
    if (_geneFilterHandler && gf) gf.removeEventListener('change', _geneFilterHandler);
    _geneFilterHandler = null;

    const facets = metadata.facets;
    const legacyInline = !facets && metadata.expression_lod && metadata.expression_lod.enabled;
    if (!facets && !legacyInline) return;
    const layer = (facets && facets.layer) || (metadata.expression_lod && metadata.expression_lod.layer) || 'cells';
    const isStore = !!facets && facets.storage !== 'inline';
    // WIDE stores (one column per marker) get a marker dropdown of their own; the feature filter holds cell
    // types there. LONG stores: the gene store follows the feature filter, every further store gets a dropdown.
    const isWide = !!(facets && facets.layout === 'wide');
    const stores = (isStore && !isWide) ? longStores(facets) : [];
    const geneStore = primaryStore(stores);
    const further = furtherStores(stores);
    // The overlay's floor: the facet layer's first zoom, at least 3, but never past the data.
    const ld = (metadata.vectors.layers || []).find((l) => l.id === layer) || {};
    const floor = Math.min(frame.vectorMaxZoom, Math.max(3, ld.min_zoom || 0));
    const expr = env.expr = { on: false, layer, floor, gene: '', store: isStore, values: null, max: 1 };
    let cb = null;   // the Cell Expression tick box

    // Read the selection's values before the cells are recoloured, so they change in one pass. The values
    // become the shown ones only if this load is still the latest.
    async function loadSelection() {
        const number = _exprLatest.next();
        const name = _selGene, st = _selStore;
        let values = null, max = 1;
        if (name && isStore) {
            if (isWide) {
                values = await facetWideMap(datasetId, facets, name);
                values.forEach((v) => { if (v > max) max = v; });
            } else if (st) {
                values = await facetLongMap(datasetId, st, name);
                max = rampMax(values.values(), st);
            } else {
                values = new Map();
            }
        }
        if (!_exprLatest.isLatest(number)) return false;
        expr.gene = name;
        if (name && isStore) { expr.values = values; expr.max = max; _valuesOf = { datasetId, store: st, name }; }
        else if (name) { expr.max = _geneMaxInline(name); }
        return true;
    }
    async function show() {
        if (datasetId !== currentDatasetId || env.expr !== expr || !cb || !cb.checked) return;
        let shown = false;
        try { shown = await loadSelection(); } catch (e) { console.warn('The facet store could not be read:', e); return; }
        if (!shown || !cb.checked || datasetId !== currentDatasetId || env.expr !== expr) return;
        expr.on = true;
        restyle('all');
    }

    const furtherSelects = [];
    let mf = null;   // the marker dropdown of a wide store
    // What colours the cells now. WIDE: the marker dropdown. LONG: a further store's dropdown with a selection,
    // else the feature filter on the gene store.
    function useSource() {
        if (isWide) { _selStore = null; _selGene = (mf && mf.value) || ''; return; }
        const chosen = furtherSelects.find((o) => o.sel.value);
        if (chosen) { _selStore = chosen.store; _selGene = chosen.sel.value; return; }
        _selStore = geneStore;
        _selGene = ((isStore && !geneStore) ? '' : (gf && gf.value)) || '';
    }

    if (!isWide && gf) {
        _geneFilterHandler = () => {
            const store = _selStore, name = _selGene;
            useSource();   // no repaint while a further store colours the cells: the gene then only filters points
            if (_selStore !== store || _selGene !== name) show();
        };
        gf.addEventListener('change', _geneFilterHandler);
    }
    if (panel) further.forEach((st) => {
        _el('div', 'panel-divider facet-store-control', panel);
        const title = _el('div', 'panel-title facet-store-control', panel);
        title.textContent = st.label + ' (Cell Expression)';
        const sel = _el('select', 'facet-store-filter facet-store-control', panel);
        sel.dataset.store = st.name;
        const first = _el('option', '', sel);
        first.value = ''; first.textContent = 'Select ' + st.label.toLowerCase() + '…';
        facetStoreNames(datasetId, st).then((names) => {
            names.slice().sort().forEach((n) => { const o = _el('option', '', sel); o.value = n; o.textContent = n; });
        }).catch((e) => { console.warn('names of the ' + st.name + ' store could not be read', e); });
        sel.addEventListener('change', () => {
            if (sel.value) furtherSelects.forEach((o) => { if (o.sel !== sel) o.sel.value = ''; });
            useSource(); show();
        });
        furtherSelects.push({ sel, store: st });
    });
    if (isWide) {
        const names = Object.keys(facets.fields || {}).slice().sort();
        if (names.length && panel) {
            _el('div', 'panel-divider facet-store-control', panel);
            const t = _el('div', 'panel-title facet-store-control', panel);
            t.textContent = 'Marker (Cell Expression)';
            mf = _el('select', 'facet-store-control', panel);
            mf.id = 'marker-filter';
            const first = _el('option', '', mf);
            first.value = ''; first.textContent = 'Select marker…';
            names.forEach((n) => { const o = _el('option', '', mf); o.value = n; o.textContent = n; });
            mf.addEventListener('change', () => { useSource(); show(); });
        }
        // The hover panel reads the whole store: it must be there before the first hover.
        if (facets.prefetch) facetPrefetchAll(datasetId, facets).catch((e) => { console.warn('The facet store could not be read:', e); });
    }

    const toggles = document.getElementById('layer-toggles');
    if (!toggles) return;
    const w = _el('label', 'layer-toggle', toggles);
    cb = _el('input', '', w);
    cb.type = 'checkbox'; cb.checked = false;
    cb.addEventListener('change', () => {
        if (cb.checked) { useSource(); show(); }
        else if (env.expr === expr) { expr.on = false; restyle('all'); }   // a load still in flight keeps its values; show adds nothing
    });
    const sw = _el('span', 'layer-swatch', w);
    sw.style.background = 'linear-gradient(90deg,#00007f,#0000ff,#00ffff,#00ff00,#ffff00,#ff0000,#7f0000)';
    w.appendChild(document.createTextNode('Cell Expression'));
}

// ---------------------------------------------------------------------------------------------------------
async function loadDatasets() {
    const resp = await fetch(`${BASE_URL}/tiles2d/datasets.json`);
    const datasets = await resp.json();
    const select = document.getElementById('dataset-select');
    select.innerHTML = '';
    datasets.forEach((ds) => {
        const opt = document.createElement('option');
        opt.value = ds.id;
        opt.textContent = ds.name;
        select.appendChild(opt);
    });
    // `?dataset=<id>` (a catalogue link) opens that dataset and hides the dropdown.
    select.addEventListener('change', () => loadDataset(select.value));
    if (datasets.length > 0) {
        const wantedId = PARAMS.get('dataset');
        const wanted = wantedId ? datasets.find((d) => d.id === wantedId) : null;
        const initial = wanted || datasets[0];
        select.value = initial.id;
        if (wanted) {
            const box = document.getElementById('dataset-selector');
            if (box) box.style.display = 'none';
        }
        await loadDataset(initial.id);
    }
}

// A dataset whose descriptor cannot be loaded changes nothing of the one drawn: the selector, the guards and the
// Properties panel are the drawn dataset's again, so the failed one can be chosen again. With nothing drawn the
// selector shows no dataset, so that choosing any, the failed one included, is a change. Said in the layer panel
// and the console.
function _loadFailed(datasetId, error) {
    const text = `Dataset ${datasetId} cannot be loaded: ${(error && error.message) || String(error)}`;
    console.warn(text);
    LayerPanel.rasterNote(text);
    currentDatasetId = frame ? frame.id : null;
    if (!frame) {
        document.getElementById('dataset-select').selectedIndex = -1;
        return;
    }
    datasetLoad = frame.load;
    document.getElementById('dataset-select').value = frame.id;
    if (metadata.properties) PropertiesPanel.show(metadata.properties);
}

async function loadDataset(datasetId) {
    if (datasetId === currentDatasetId) return;
    currentDatasetId = datasetId;
    const load = datasetLoad = ++loads;
    // Nothing of the previous dataset stays in the panels while this one loads: its properties, a feature pinned
    // or hovered in Feature Info, the cursor readout. Its layers stay drawn until this descriptor is in.
    PropertiesPanel.clear();
    InfoPanel.unpin();
    _readoutEl.textContent = '—';
    _resetLoading();
    let vm;
    try {
        vm = await loadDescriptor(BASE_URL, datasetId);
    } catch (e) {
        if (load === datasetLoad) _loadFailed(datasetId, e);   // a switch given up since says nothing
        return;
    }
    if (load !== datasetLoad) return;   // the user switched again while the descriptor loaded
    metadata = vm.meta;
    _carrier = activeCarrier(metadata, _rasterAsked);
    if (metadata.properties) PropertiesPanel.show(metadata.properties);

    // Nothing of the previous dataset stays, nor a feature pinned or a position read while this one loaded.
    frame = null;
    InfoPanel.unpin();
    _readoutEl.textContent = '—';
    _dropStack();
    _dropExpression();
    _rasterOpts = null;
    _curZ = _shownZ = 0; window.__curZ = 0;
    _vectorTiles.clear();
    hiddenLayers.clear();
    hoverListeners.length = 0;
    env.hoverLine = null; env.filterValue = ''; env.hiddenCats = null; env.catOf = null; env.colors = null;
    window._hiddenGeneCategories = null; window._geneCategoryMap = null;
    render();
    _resetLoading();

    // The colour map, if the dataset has one. It is taken only by the load still wanted: the colour map of a switch
    // given up must not colour the dataset drawn since.
    let colorMap = null;
    try {
        const cmResp = await fetch(`${BASE_URL}/tiles2d/${datasetId}/gene_colormap.json`);
        if (cmResp.ok) {
            const cm = await cmResp.json();
            const colors = new Map();
            for (const catDef of Object.values(cm.categories)) {
                const c = S.rgb(catDef.color) || S.DEFAULT_RGB;
                for (const gene of catDef.genes) colors.set(gene, c);
            }
            colorMap = { colors, defaultRgb: S.rgb(cm.default_color || '#888888') || [136, 136, 136] };
        }
    } catch (_) { /* no colour map */ }
    if (load !== datasetLoad) return;
    if (colorMap) { env.colors = colorMap.colors; env.defaultRgb = colorMap.defaultRgb; }

    const umPerPx = metadata.um_per_px;
    const r0 = _rasterOf(metadata);
    const [imgW, imgH] = r0.image_size_px;
    const rasterMaxZoom = r0.max_zoom;
    const layers = (metadata.vectors && metadata.vectors.layers) || [];
    // A very dense point layer starts unticked (PointDensity.mjs).
    for (const layerDef of layers) {
        if (startsHidden(layerDef, { image_size_px: [imgW, imgH], max_zoom: rasterMaxZoom })) hiddenLayers.add(layerDef.id);
    }
    // A z-stack's per-plane source and the layers' tag scales; what cannot be used is said once and left out.
    const { planes, tagScales } = readPlanes(metadata, (text) => { console.warn(`Dataset ${datasetId}: ${text}`); });
    const byId = {};
    for (const layerDef of layers) {
        byId[layerDef.id] = Object.assign({}, layerDef, {
            rgb: S.rgb(layerDef.color) || S.DEFAULT_RGB, tag_scales: tagScales[layerDef.id] || null,
        });
    }
    const k = 2 ** rasterMaxZoom;
    const imgBox = imageBox([imgW, imgH], rasterMaxZoom);
    // A descriptor without `bounds` (a raster-only dataset) spans its raster.
    const b = metadata.bounds_um || [0, 0, imgW * umPerPx, imgH * umPerPx];
    const dataBox = [b[0] / umPerPx / k, b[1] / umPerPx / k, b[2] / umPerPx / k, b[3] / umPerPx / k];

    // Raster-only: the raster sets the limits and may be zoomed OVERZOOM levels past its finest tiles.
    const realLayers = _realLayers(metadata);
    const rasterOnly = realLayers.length === 0;
    const vectorMaxZoom = rasterOnly ? rasterMaxZoom : Math.max(...realLayers.map((l) => l.max_zoom));
    // The layers with a per-plane form: one definition per layer id, with the per-plane layer's zoom range.
    const planeDefs = planeLayers(planes, realLayers);
    const planeById = {};
    for (const l of planeDefs) planeById[l.id] = Object.assign({}, byId[l.id], { min_zoom: l.min_zoom || 0, max_zoom: l.max_zoom });
    const planeZoom = zoomRange(planeDefs);
    const mapMaxZoom = rasterOnly ? rasterMaxZoom + OVERZOOM
        : Math.max(rasterMaxZoom, vectorMaxZoom, planeZoom ? planeZoom.maxZoom : 0);
    frame = {
        id: datasetId, load,   // the dataset drawn and its load: a failed switch goes back to them
        byId, planeById, rasterMaxZoom, vectorMaxZoom, mapMaxZoom,
        // No vector tile is asked for below the earliest layer's first zoom: the heavy low-zoom tiles of a huge
        // dataset stay unread, and the image is the overview there.
        vector: rasterOnly ? null : { minZoom: Math.min(...layers.map((l) => l.min_zoom || 0)), maxZoom: vectorMaxZoom, extent: imgBox },
        // The per-plane source, in its own zoom range; `thisPlane` holds the layers on This plane (none at first).
        planes: planeZoom ? { path: planes.path, layers: planeDefs, minZoom: planeZoom.minZoom, maxZoom: planeZoom.maxZoom,
                              extent: imgBox, thisPlane: new Set() } : null,
    };

    _firstView(dataBox, mapMaxZoom);
    LayerPanel.init(metadata, _carrier ? _rasterHandle : null, rasterOnly ? null : _vectorHandle, hiddenLayers, datasetId, {
        min: POINT_RADIUS.min, max: POINT_RADIUS.max, step: POINT_RADIUS.step, value: env.pointRadius,
        onChange(value) {
            const before = env.pointRadius;
            env.pointRadius = pointRadius(value);
            if ((before < 3) !== (env.pointRadius < 3)) lineVersion++;   // the outline width changes at 3 px
            render();
            return env.pointRadius;
        },
    });
    LayerPanel.carrierSwitch(metadata.raster_carriers, _carrier, (kind) => {
        if (load === datasetLoad) _setCarrier(kind);
    });
    _planeSwitches(load);
    _initStackView(metadata);
    _buildRaster(datasetId);   // at once for tiles; a store is opened first, and the rest does not wait for it
    _setupExpression(datasetId);
    _updateZoomUI();
    _updateScaleBar();
    render();
}

function initMap() {
    deckgl = new D.Deck({
        parent: mapEl,
        views: new D.OrthographicView({ id: 'main', flipY: true }),
        controller: { dragRotate: false, touchRotate: false, keyboard: true, doubleClickZoom: true },
        viewState: view,
        layers: [],
        pickingRadius: 2,
        // Tile buffers are large and built once: no spare room in them, and none kept after a tile goes.
        _typedArrayManagerProps: { overAlloc: 1, poolSize: 0 },
        onViewStateChange: ({ viewState, interactionState }) => { _setView(viewState, interactionState || {}); },
        onInteractionStateChange: (s) => {
            _navigating = !!(s.isDragging || s.isPanning || s.isZooming || s.inTransition);
            _pushLoading();
        },
        getCursor: ({ isDragging, isHovering }) => (isDragging ? 'grabbing' : (isHovering ? 'pointer' : 'grab')),
        onError: (e) => { console.error('deck.gl:', e); },
    });
    mapEl.addEventListener('pointermove', _onPointerMove);
    document.getElementById('zoom-in').addEventListener('click', () => _zoomBy(1));
    document.getElementById('zoom-out').addEventListener('click', () => _zoomBy(-1));
    // For the browser console and the tests.
    window._deckViewer = {
        get deck() { return deckgl; },
        get view() { return view; },
        get metadata() { return metadata; },
        get env() { return env; },
        get channels() { return _chans; },
        get slice() { return { shown: _shownZ, target: _curZ }; },
        // the layers with a per-plane form and those on This plane, or null without a per-plane source
        get planes() {
            const p = frame && frame.planes;
            return p ? { layers: p.layers.map((l) => l.id), thisPlane: Array.from(p.thisPlane), minZoom: p.minZoom, maxZoom: p.maxZoom } : null;
        },
        setView(next) { _setView(Object.assign({}, view, next)); },
    };
}

// deck.gl draws with WebGL2. Without it the page makes no map and loads no dataset: the map area says so and
// links to the Leaflet page (webgl.mjs), and the controls, which would do nothing, are not shown (css/deck.css).
// `onError` above stays a console line: it also fires for a single tile.
if (hasWebGL2(document)) {
    initMap();
    loadDatasets();
} else {
    document.body.classList.add('without-webgl2');
    mapEl.appendChild(noWebGL2Note(document, location.search));
}
