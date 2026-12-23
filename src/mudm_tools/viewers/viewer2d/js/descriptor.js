// viewer2d/js/descriptor.js
//
// The 2D viewer's SINGLE descriptor loader. Every viewer consumes the muDM `TileModel` (served as
// tilejson.json) — NOT the bespoke metadata.json. This module fetches tilejson.json, and (for the migration
// window) falls back to metadata.json if the muDM descriptor isn't present yet, so the live site never breaks.
//
// It exposes two pure adapters (testable in Node, no fetch):
//   tileModelToMetadata(tj)   muDM TileModel  → the metadata.json-shaped object the viewer engine reads
//   metadataToViewModel(meta) metadata shape  → a stable, camelCase ViewModel the UI code reads
// and one async entry point:
//   loadDescriptor(baseUrl, id) -> ViewModel   (with `.meta` = the metadata-shaped view, for the engine)
//
// Building the ViewModel FROM the reconstructed metadata shape means the ViewModel is identical whether the
// source was tilejson.json or a raw metadata.json — the rest of the viewer is descriptor-shape-agnostic.

const OME_ZARR_MEDIA_TYPE = "application/vnd.ome.zarr";

// --- muDM TileModel → metadata.json shape --------------------------------------------------------------
// Maps the muDM first-class + sanctioned foreign members back onto the flat metadata shape the viewer's
// (raster / vector / 2.5D / facet) machinery already consumes.
export function tileModelToMetadata(tj) {
    const assets = tj.assets || [];
    const ms = tj.multiscale || {};
    const axes = ms.axes || [];
    const scaleT = (ms.coordinateTransformations || []).find((t) => t.type === "scale");
    const scale = scaleT ? scaleT.scale : null;
    const umPerPx = scale ? scale[0] : (tj["mudm:um_per_px"] != null ? tj["mudm:um_per_px"] : 1);
    const hasZ = axes.some((a) => a.name === "z");

    // Two carriers of one image: tile pyramids (`rasters`) and OME-Zarr stores (`store_rasters`), kept apart.
    // `raster_carriers` lists the kinds in the order of their first assets: the viewer draws the first.
    const rasterAssets = assets.filter((a) => a.role === "raster");
    const isStore = (a) => a.media_type === OME_ZARR_MEDIA_TYPE;
    const tileAssets = rasterAssets.filter((a) => !isStore(a));
    const storeAssets = rasterAssets.filter(isStore);
    const rasters = tileAssets.map((a) => {
        const r = {
            id: a.title || a.channel, name: a.title || a.channel, channel: a.channel,
            path: a.href, image_size_px: a.image_size_px, max_zoom: a.max_zoom,
            tile_size: a.tile_size || 256, is_default: !!a.is_default,
            description: a.description,  // the importer's per-channel detail (shown in the channel rows)
        };
        // The channel's colour, when the asset names one; else the page picks.
        if (a["mudm:color"] !== undefined) r.color = a["mudm:color"];
        // What a pixel of the tiles is, when the asset says: "rgb" for a colour picture (see isColourPicture).
        if (a["mudm:color_model"] !== undefined) r.color_model = a["mudm:color_model"];
        return r;
    });
    // A store asset's index on the store's channel axis: its `mudm:channel_index`, else its position among
    // the assets of the same store (`href`), in descriptor order.
    const sharing = new Map();
    const storeRasters = storeAssets.map((a) => {
        const position = sharing.get(a.href) || 0;
        sharing.set(a.href, position + 1);
        return {
            id: a.title || a.channel, name: a.title || a.channel, channel: a.channel,
            href: a.href, image_size_px: a.image_size_px, max_zoom: a.max_zoom,
            is_default: !!a.is_default, description: a.description,
            channel_index: a["mudm:channel_index"] != null ? a["mudm:channel_index"] : position,
            window: a["mudm:window"], color: a["mudm:color"],
        };
    });
    const carriers = [];
    rasterAssets.forEach((a) => {
        const kind = isStore(a) ? "store" : "tiles";
        if (!carriers.includes(kind)) carriers.push(kind);
    });
    // Two vector sources: the plain one (`vectors`), the first vector asset that is not the per-plane form of
    // another, and the per-plane one (`vectors_planes`, a z-stack's layers tiled plane by plane), the first that is.
    const vectorAssets = assets.filter((a) => a.role === "vector");
    const vec = vectorAssets.find((a) => a["mudm:per_plane_of"] == null);
    const perPlane = vectorAssets.find((a) => a["mudm:per_plane_of"] != null);
    const layers = (tj.vector_layers || []).map((l) => {
        const layer = {
            id: l.id, name: l["mudm:label"] || l.id, type: l["mudm:type"] || l.description || "polygon",
            color: l["mudm:color"] || null, min_zoom: l.minzoom || 0,
            max_zoom: (l.maxzoom != null ? l.maxzoom : undefined),
            feature_count: l["mudm:feature_count"],
        };
        if (l["mudm:tag_scales"] !== undefined) layer.tag_scales = l["mudm:tag_scales"];
        return layer;
    });

    const meta = {
        name: tj.name,
        platform: tj["mudm:platform"] || null,
        um_per_px: umPerPx,
        bounds_um: tj.bounds || null,
        vectors: {
            path: vec ? vec.href : "vectors/{z}/{x}/{y}.pbf",
            layers: layers,
            feature_label: tj["mudm:feature_label"] || undefined,
            feature_label_plural: tj["mudm:feature_label_plural"] || undefined,
        },
    };
    // The per-plane source's layers are the `vector_layers` entries it names (an unknown name stays a bare id,
    // which the page then leaves out). Whether the page can use it is the page's to judge (deck/planes.mjs).
    if (perPlane) {
        const named = Array.isArray(perPlane["mudm:layers"]) ? perPlane["mudm:layers"] : [];
        meta.vectors_planes = {
            path: perPlane.href, per_plane_of: "vectors",
            layers: named.map((id) => {
                const layer = Object.assign({}, layers.find((l) => l.id === id) || { id });
                const s = layer.tag_scales;
                if (s && typeof s === "object" && !Array.isArray(s)) layer.tag_scales = Object.assign({}, s);
                return layer;
            }),
        };
    }
    // dataset-level summary values (shown by the properties panel); only an object is carried over
    if (tj["mudm:properties"] && typeof tj["mudm:properties"] === "object") {
        meta.properties = tj["mudm:properties"];
    }
    const dflt = rasters.find((r) => r.is_default) || rasters[0];
    // singular `raster` for the common single-channel, non-2.5D case (the viewer's simple path); `rasters`
    // for multichannel / 2.5D (drives the channel selector).
    if (rasters.length === 1 && !hasZ) {
        // The toggle's `label` comes from the asset's `title` when it has one (an image that is not the
        // platform's usual one, e.g. immunofluorescence on a platform whose default is H&E). NB: never from
        // `channel` — a single raster's channel is the generic "morphology" placeholder; without a title the
        // label stays unset and LayerPanel._rasterLabel picks the per-platform default (xenium→DAPI,
        // visium→H&E, …), matching what the raw metadata.json path produces.
        meta.raster = { path: dflt.path, image_size_px: dflt.image_size_px, max_zoom: dflt.max_zoom,
                        tile_size: dflt.tile_size, min_zoom: 0 };
        if (tileAssets[0].title) meta.raster.label = tileAssets[0].title;
    }
    if (rasters.length) meta.rasters = rasters;
    if (storeRasters.length) meta.store_rasters = storeRasters;
    meta.raster_carriers = carriers;
    if (hasZ && ms["mudm:slice_count"] != null) {
        meta.depth = { slice_count: ms["mudm:slice_count"], z_index_format: ms["mudm:z_index_format"],
                       z_spacing_um: (scale && scale.length > 2) ? scale[2] : undefined };
        // where the first plane lies on the z axis, in micrometres: kept for readers, nothing draws from it
        if (ms["mudm:z_origin_um"] != null) meta.depth.z_origin_um = ms["mudm:z_origin_um"];
    }
    // facet store: rebuild the block from the facet asset(s) (which carry layer/storage/prefetch/fields +
    // per-asset facet/layout/key/columns, and what a store says about itself: name, value, value_metric,
    // value_scale, terms) + the facet layer's fieldenums (the panel — kept off the asset).
    const facetAssets = assets.filter((a) => a.role === "facets");
    if (facetAssets.length) {
        const a0 = facetAssets[0];
        const facetLayer = a0.layer || (layers[0] && layers[0].id);
        const tl = (tj.vector_layers || []).find((l) => l.id === facetLayer) || {};
        meta.facets = {
            layer: a0.layer || facetLayer, key: a0.key, storage: a0.storage || "asset",
            layout: a0.layout, prefetch: !!a0.prefetch,
            fields: a0.fields || tl.fields || {}, fieldenums: tl.fieldenums || undefined,
            assets: facetAssets.map((a) => {
                const o = { role: "facets", href: a.href, media_type: a.media_type };
                ["facet", "layout", "key", "columns", "sorted_by", "rows",
                 "name", "title", "layer", "fields", "value", "value_metric", "value_scale", "terms"].forEach((k) => {
                    if (a[k] !== undefined) o[k] = a[k];
                });
                return o;
            }),
        };
    }
    const gl = assets.find((a) => a.role === "gene_list");
    const cm = assets.find((a) => a.role === "colormap");
    if (gl) meta._gene_list_href = gl.href;
    if (cm) meta._colormap_href = cm.href;
    return meta;
}

// Does the dataset have picture tiles to draw? False for a dataset with vector layers only, and for one that
// lists its image only as an OME-Zarr store: the viewer then makes no tile layer, instead of requesting a
// default tile path that does not exist.
export function hasTileRaster(meta) {
    return !!(meta && (meta.raster || (meta.rasters && meta.rasters.length)));
}

// The carriers a dataset lists, first-listed first. A metadata.json has no list: its tiles, if any.
function carriersOf(meta) {
    if (meta && Array.isArray(meta.raster_carriers)) return meta.raster_carriers;
    return hasTileRaster(meta) ? ["tiles"] : [];
}

// The carrier to draw: `wanted` ("tiles" or "store") when the dataset lists it, else the first listed; null
// for a dataset without a raster.
export function activeCarrier(meta, wanted) {
    const listed = carriersOf(meta);
    if (wanted && listed.includes(wanted)) return wanted;
    return listed.length ? listed[0] : null;
}

// Are a tile entry's tiles a colour picture (`color_model` "rgb": a stained section, a photograph)? Such tiles are
// drawn as stored. Anything else is one intensity per pixel, drawn in the channel's colour. White as the
// channel's colour is not this: it says how to draw, not what the tiles are.
export function isColourPicture(entry) {
    return !!entry && typeof entry.color_model === "string" && entry.color_model.toLowerCase() === "rgb";
}

// The channels of a carrier: the tile assets or the store assets, in descriptor order.
export function channelsOf(meta, carrier) {
    if (!meta) return [];
    if (carrier === "tiles") return meta.rasters || [];
    if (carrier === "store") return meta.store_rasters || [];
    return [];
}

// The frame of a dataset that has no raster, in pixels, from its bounds in micrometres. A pixel is a
// micrometre over the pixel size, counted from the frame's origin: the frame reaches the far corner of the
// bounds, also when the data does not start at the origin.
export function frameSizeFromBounds(boundsUm, umPerPx) {
    const b = boundsUm || [0, 0, 1, 1];
    const upp = umPerPx || 1;
    return [Math.ceil(b[2] / upp), Math.ceil(b[3] / upp)];
}

// The deepest zoom any data of a dataset has: the larger of its drawn raster's max_zoom (null or undefined
// without a raster) and the max_zoom of its real vector layers. 0 with neither, never -Infinity.
export function dataMaxZoom(rasterMaxZoom, layers) {
    let z = rasterMaxZoom || 0;
    for (const l of layers || []) z = Math.max(z, l.max_zoom || 0);
    return z;
}

// --- metadata.json shape → ViewModel -------------------------------------------------------------------
export function metadataToViewModel(meta) {
    const rastersRaw = meta.rasters
        || (meta.raster ? [Object.assign({}, meta.raster,
                { channel: meta.raster.label || meta.raster.channel || "morphology", is_default: true })]
            : []);
    const rasters = rastersRaw.map((r) => ({
        channel: r.channel || r.name || r.id || "morphology",
        pathTemplate: r.path,
        imageSizePx: r.image_size_px || null,
        maxZoom: r.max_zoom != null ? r.max_zoom : null,
        tileSize: r.tile_size || 256,
        isDefault: !!r.is_default,
    }));
    // exactly one default channel (fallback: the first) so the viewer always has a channel to show
    if (rasters.length && !rasters.some((r) => r.isDefault)) rasters[0].isDefault = true;

    const vlayers = (meta.vectors && meta.vectors.layers) || [];
    const layers = vlayers.map((l) => ({
        id: l.id, type: l.type, color: l.color || null, label: l.name || l.id,
        minZoom: l.min_zoom || 0, maxZoom: l.max_zoom != null ? l.max_zoom : null,
        featureCount: l.feature_count,
    }));
    const rmax = rasters.reduce((m, r) => Math.max(m, r.maxZoom || 0), 0);
    const lmax = layers.reduce((m, l) => Math.max(m, l.maxZoom || 0), 0);

    const f = meta.facets;
    const featureLabel = (meta.vectors && meta.vectors.feature_label) || "Gene";
    return {
        name: meta.name,
        platform: meta.platform || null,
        properties: meta.properties || null,
        umPerPx: meta.um_per_px,
        boundsUm: meta.bounds_um || null,
        zoomMin: 0,
        zoomMax: Math.max(rmax, lmax),
        rasters,
        vectorPath: (meta.vectors && meta.vectors.path) || "vectors/{z}/{x}/{y}.pbf",
        layers,
        featureLabel,
        featureLabelPlural: (meta.vectors && meta.vectors.feature_label_plural)
            || (featureLabel.toLowerCase() + "s"),
        depth: meta.depth ? {
            sliceCount: meta.depth.slice_count,
            zSpacingUm: meta.depth.z_spacing_um,
            zIndexFormat: meta.depth.z_index_format || "z{:03d}",
        } : null,
        facets: f ? {
            layer: f.layer, key: f.key, layout: f.layout, storage: f.storage || "asset",
            prefetch: !!f.prefetch, fields: f.fields || {}, fieldenums: f.fieldenums || null,
            assetHref: (f.assets && f.assets[0] && f.assets[0].href) || null,
        } : null,
        geneListHref: meta._gene_list_href || "gene_list.json",
        colormapHref: meta._colormap_href || "gene_colormap.json",
    };
}

// --- async loader: tilejson.json (the muDM descriptor), else metadata.json (transition fallback) -------
export async function loadDescriptor(baseUrl, id) {
    let meta = null;
    try {
        const r = await fetch(`${baseUrl}/tiles2d/${id}/tilejson.json`);
        if (r.ok) {
            meta = tileModelToMetadata(await r.json());
            meta._source = "tilejson";
        }
    } catch (_) { /* fall through to metadata.json */ }
    if (!meta) {
        const r = await fetch(`${baseUrl}/tiles2d/${id}/metadata.json`);
        // No descriptor at either address: the status says so (an error page's body is no descriptor).
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        meta = await r.json();
        meta._source = "metadata";
    }
    const vm = metadataToViewModel(meta);
    vm.meta = meta;   // the metadata-shaped view the 2.5D / facet engine reads (same descriptor, one fetch)
    return vm;
}
