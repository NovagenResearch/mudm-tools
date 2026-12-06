import { asyncBufferFromUrl, parquetMetadataAsync, parquetReadObjects } from "./vendor/hyparquet.min.js";

function _cellExprRamp(t){
  t = Math.max(0, Math.min(1, Math.cbrt(t)));
  // jet colormap: dark-blue -> blue -> cyan -> green -> yellow -> red -> dark-red
  const s=[[0,0,143],[0,0,255],[0,255,255],[0,255,0],[255,255,0],[255,0,0],[128,0,0]];
  const f=t*(s.length-1), i=Math.min(Math.floor(f), s.length-2), g=f-i, a=s[i], b=s[i+1];
  return 'rgb('+Math.round(a[0]+(b[0]-a[0])*g)+','+Math.round(a[1]+(b[1]-a[1])*g)+','+Math.round(a[2]+(b[2]-a[2])*g)+')';
}
const _CELL_EXPR_MAX = 300;  // total_counts normalization for the cbrt ramp (breast cells ~10-300)
// legacy inline fallback: pull one gene's count out of a sparse {"GENE":n,...} expression tag (no full parse)
function _geneCountInline(exprStr, g){
  if (!exprStr || !g) return 0;
  const key = '"' + g + '":';
  const i = exprStr.indexOf(key);
  if (i < 0) return 0;
  let j = i + key.length, n = '';
  while (j < exprStr.length) { const ch = exprStr[j]; if (ch >= '0' && ch <= '9') { n += ch; j++; } else break; }
  return n ? +n : 0;
}
function _facetParquetHref(facets, facetName){
  const a = ((facets && facets.assets) || []).find(x => x.facet === facetName && String(x.media_type||'').indexOf('parquet') >= 0);
  return a ? a.href : null;
}
function _statToStr(v){
  if (v == null) return null;
  if (typeof v === 'string') return v;
  if (v instanceof Uint8Array) return new TextDecoder().decode(v);
  return String(v);
}
// Range-read one gene's (cell_id -> count) from facets/expression.parquet. The file is sorted by `gene`,
// so we read ONLY the row-group span whose [min,max] gene stats include the target (full read if stats absent).
async function _facetGeneMap(datasetId, facets, gene){
  window._facetCache = window._facetCache || {};
  if (window._facetCache[gene]) return window._facetCache[gene];
  const href = _facetParquetHref(facets, 'gene');
  const m = new Map();
  if (!href || !gene) return m;
  const url = `${BASE_URL}/tiles2d/${datasetId}/${href}`;
  const file = await asyncBufferFromUrl({ url });
  const md = await parquetMetadataAsync(file);
  const rgs = md.row_groups || [];
  let cum = 0, rowStart = -1, rowEnd = -1;
  for (const rg of rgs){
    const n = Number(rg.num_rows);
    const col = (rg.columns||[]).find(c => (((c.meta_data && c.meta_data.path_in_schema)||[]).join('.')) === 'gene');
    const st = col && col.meta_data && col.meta_data.statistics;
    const lo = st ? _statToStr(st.min_value != null ? st.min_value : st.min) : null;
    const hi = st ? _statToStr(st.max_value != null ? st.max_value : st.max) : null;
    const hit = (lo == null || hi == null) ? true : (gene >= lo && gene <= hi);
    if (hit){ if (rowStart < 0) rowStart = cum; rowEnd = cum + n; }
    cum += n;
  }
  if (rowStart < 0){ window._facetCache[gene] = m; return m; }
  const rows = await parquetReadObjects({ file, metadata: md, columns: ['cell_id','gene','count'], rowStart, rowEnd });
  for (const r of rows){ if (r.gene === gene) m.set(String(r.cell_id), Number(r.count)); }
  window._facetCache[gene] = m;
  return m;
}
// Locate the WIDE-layout facet asset (one float column per marker, keyed by cell_id). Selected by the
// asset's `layout`, not by a facet name (a wide store has no per-row `facet`/`gene` discriminator column).
function _facetWideHref(facets){
  const a = ((facets && facets.assets) || []).find(x => x.layout === 'wide');
  return a ? a.href : null;
}
// Wide layout: read ONE marker COLUMN (+ the cell_id join column ONCE, cached) and join by cell_id. Reading a
// single column keeps the over-the-wire cost ~1 column even on a many-marker store; the column-store BSS
// encoding means each marker is its own contiguous span. Cached per marker (window._facetCache[marker]).
async function _facetMarkerMap(datasetId, facets, marker){
  window._facetCache = window._facetCache || {};
  if (window._facetCache[marker]) return window._facetCache[marker];
  const href = _facetWideHref(facets);
  const m = new Map();
  if (!href || !marker) return m;
  const url = `${BASE_URL}/tiles2d/${datasetId}/${href}`;
  const file = await asyncBufferFromUrl({ url });
  const md = await parquetMetadataAsync(file);
  if (!window._facetCellIds){  // read the cell_id join column ONCE, reuse for every marker
    const idr = await parquetReadObjects({ file, metadata: md, columns: ['cell_id'] });
    window._facetCellIds = idr.map(r => String(r.cell_id));
  }
  const col = await parquetReadObjects({ file, metadata: md, columns: [marker] });
  for (let i = 0; i < col.length; i++) m.set(window._facetCellIds[i], Number(col[i][marker]));
  window._facetCache[marker] = m;
  return m;
}
// Prefetch the WHOLE wide store (small datasets only — gated on facets.prefetch). After this, every marker
// switch is purely client-side (read window._facetWide.get(cid)[marker]); no further network reads.
async function _facetPrefetchAll(datasetId, facets){
  if (window._facetWide) return;
  const href = _facetWideHref(facets);
  if (!href) return;
  const url = `${BASE_URL}/tiles2d/${datasetId}/${href}`;
  const file = await asyncBufferFromUrl({ url });
  const md = await parquetMetadataAsync(file);
  const rows = await parquetReadObjects({ file, metadata: md });  // all columns, once
  window._facetWide = new Map(rows.map(r => [String(r.cell_id), r]));
}
// Wide-store helper: build the selected marker's (cell_id -> value) map. When the whole store is prefetched,
// this is a client-side projection of window._facetWide; otherwise it range-reads the single marker column.
async function _facetWideMap(datasetId, facets, marker){
  if (!marker) return new Map();
  if (facets && facets.prefetch){
    await _facetPrefetchAll(datasetId, facets);
    const m = new Map();
    if (window._facetWide){ window._facetWide.forEach(function(row, cid){ m.set(cid, Number(row[marker])); }); }
    return m;
  }
  return _facetMarkerMap(datasetId, facets, marker);
}
window._facetDebug = (function(){ try { return new URLSearchParams(location.search).has('debug'); } catch(_){ return false; } })();
// Build the muDM Feature JSON for a hovered cell AS IT IS DEFINED: type/id/geometry + the inline scalar
// PROPERTIES (storage: inline) + the declared facets as DEFERRED REFERENCES ($ref to the Asset, keyed by the
// feature id). Nothing is resolved/inlined here — the deferral is the point, and showing it as a reference is
// both faithful and instant (reads props + the declared schema; no store fetch). Resolve a value via the $ref
// (e.g. DuckDB `WHERE <key>=<keyValue>`); the active gene's value is also shown dereferenced on the line above.
function _muDMFeatureJSON(props){
  const f = metadata.facets, cid = String(props.cell_id);
  const inline = {}; for (const k in props){ if (k !== 'layer_type') inline[k] = props[k]; }  // storage: inline
  const facets = {};
  (f.assets || []).forEach(function(a){
    const vocab = (f.fieldenums && f.fieldenums[a.facet]) || null;
    facets[a.facet] = {
      $ref: `${BASE_URL}/tiles2d/${window._facetDatasetId}/${a.href}`,
      mediaType: a.media_type, storage: f.storage,
      key: a.key || f.key, keyValue: cid, layout: a.layout,
      vocabulary: vocab ? { field: a.facet, size: vocab.length, declaredIn: 'TileLayer.fieldenums' } : undefined
    };
  });
  return { type: 'Feature', id: props.cell_id, featureClass: 'cell',
           geometry: { type: 'Polygon', '$tiled': `${metadata.vectors.path} + features.parquet (muDM binary tile geometry)` },
           properties: inline, facets: facets };
}
// WIDE-facet per-cell hover: the markers were STRIPPED from the tiles (surviving tile props are just
// cell_id + cell_type), so the full per-cell marker vector is read from the PREFETCHED wide store
// (window._facetWide, a cid -> {marker: value, …} Map populated by _facetPrefetchAll). We emit ONE summary
// property — every marker value, value-sorted high->low (like the old inline m_* panel) — restricted to the
// declared marker columns (Object.keys(metadata.facets.fields)). Returns true when it augmented `out`.
function _withFacetMarkers(out, cid){
  const f = metadata.facets;
  if (!f || f.layout !== 'wide' || !window._facetWide) return false;
  const row = window._facetWide.get(cid);
  if (!row) return false;
  const names = Object.keys(f.fields || {});
  const _fmt = function(v){ v = Number(v); return Math.abs(v) >= 1 ? v.toFixed(2) : Number(v.toPrecision(2)); };
  const pairs = names.map(function(k){ return [k, Number(row[k])]; })
                     .filter(function(p){ return isFinite(p[1]); })
                     .sort(function(a, b){ return b[1] - a[1]; });  // value-sorted high->low
  if (!pairs.length) return false;
  out['markers (facet)'] = pairs.map(function(p){ return p[0] + ' ' + _fmt(p[1]); }).join('  ·  ');
  return true;
}
// Surface facet data on HOVER. ONLY for cells of a facet dataset; non-facet datasets (CODEX/CosMx markers,
// transcripts, …) and non-cell features pass through unchanged — their per-object data is inline in the tile.
// LONG facets (Xenium): the selected gene's value is dereferenced inline (quick readout — never hundreds of
// genes). WIDE facets (CODEX/CosMx markers): the whole per-cell marker vector is shown from the prefetched
// store (the markers are no longer in the tile). ?debug=1 also shows the full muDM Feature JSON with the
// facets AS DEFERRED REFERENCES (instant — no whole-store load).
function _withFacets(props){
  const f = metadata.facets;
  if (!f || !props || props.cell_id == null || props.layer_type !== f.layer) return props;  // gated: non-facet → unchanged
  const cid = String(props.cell_id);
  const out = Object.assign({}, props);
  if (f.layout === 'wide'){
    _withFacetMarkers(out, cid);                      // WIDE: full per-cell marker vector from the prefetched store
  } else {
    const g = window._exprGene;                       // LONG: only the selected gene's value (no gene dump)
    if (g && window._facetMap){ const v = window._facetMap.get(cid); out[g + ' (facet)'] = (v == null ? 0 : v); }
  }
  if (window._facetDebug){ out['muDM (debug)'] = JSON.stringify(_muDMFeatureJSON(props)); }
  return out;
}
function _setupCellExpressionLayer(datasetId, imageBounds, maxZoom){
  const facets = metadata.facets;
  const legacyInline = !facets && metadata.expression_lod && metadata.expression_lod.enabled;
  if (!facets && !legacyInline) return;
  window._facetDatasetId = datasetId;  // used to build the absolute $ref href in the ?debug=1 feature JSON
  const _layer = (facets && facets.layer) || (metadata.expression_lod && metadata.expression_lod.layer) || 'cells';
  const _store = !!facets && facets.storage !== 'inline';   // true => parquet store-join; false => inline tag
  // WIDE facets (CODEX/CosMx/merscope): markers live as one float column each in the wide store; metadata
  // .facets.fields keys ARE the marker names. The categorical #gene-filter holds CELL TYPES (gene_list.json),
  // not markers, so wide datasets get a SEPARATE marker dropdown to drive the expression overlay (below);
  // #gene-filter keeps driving the cell-type coloring. LONG facets (Xenium): #gene-filter == the gene panel.
  const _isWide = !!(facets && facets.layout === 'wide');
  const _hide = { fill:false, stroke:false, weight:0, fillOpacity:0, opacity:0, radius:0 };
  const _dim = { fill:true, fillColor:'#1a1a1a', fillOpacity:0.12, weight:0, stroke:false };
  if (window._geneMax == null) window._geneMax = 1;
  window._exprGene = window._exprGene || '';

  function _cellColor(props){
    const cid = props.cell_id != null ? String(props.cell_id) : null;
    const g = window._exprGene;
    if (g){  // selected-gene mode
      let v;
      if (_store){ v = (window._facetMap && cid != null) ? window._facetMap.get(cid) : undefined; }
      else { v = props.expression != null ? _geneCountInline(props.expression, g) : undefined; }
      if (v == null || v === 0) return _dim;
      return { fill:true, fillColor:_cellExprRamp(v / window._geneMax), fillOpacity:0.9, weight:0, stroke:false };
    }
    if (props.total_counts == null) return _hide;  // all-genes: color by the inline total_counts scalar
    return { fill:true, fillColor:_cellExprRamp((+props.total_counts) / _CELL_EXPR_MAX), fillOpacity:0.85, weight:0, stroke:false };
  }

  const _styles = {};
  (metadata.vectors.layers || []).forEach(function(ld){
    _styles[ld.id] = (ld.id === _layer) ? _cellColor : function(){ return _hide; };
  });
  // Overlay tile-request floor: honor the faceted layer's declared min_zoom (e.g. merscope cells=5), so
  // enabling Cell Expression on a huge dataset doesn't brute-force its heavy low-zoom tiles. Floor at 3
  // (the overlay's prior default) so normal datasets are unchanged. Matches the base grid's gridMinZoom.
  // BUT clamp to maxZoom: a small dataset (e.g. 2.5D nuclei, maxZoom=2) has no zoom>=3, so an unclamped
  // floor of 3 makes minZoom>maxZoom -> the overlay requests ZERO tiles and never paints. Clamping to
  // maxZoom lets small sets load the overlay at their finest zoom while leaving big sets at the floor.
  const _ovFloor = Math.max(3, (((metadata.vectors.layers || []).find(function(l){ return l.id === _layer; }) || {}).min_zoom) || 0);
  const _ovMinZoom = Math.min(maxZoom, _ovFloor);
  window._cellExprGrid = L.vectorGrid.protobuf(
    _vectorTemplate(_vectorUrl(datasetId, metadata)),
    // getFeatureId populates tile._features so the join-by-cell_id recolor can repaint.
    { vectorTileLayerStyles: _styles, interactive:false, rendererFactory: L.canvas.tile, maxZoom: maxZoom, minZoom: _ovMinZoom, bounds: imageBounds,
      getFeatureId: function(f){ return (f.properties && f.properties.cell_id != null) ? 'ce_' + f.properties.cell_id : null; } }
  );

  // Fetch the selected gene's (cell_id->count) map BEFORE (re)rendering, so the overlay paints correct colors
  // in a SINGLE pass. Fetching first is what kills the flicker: adding the layer and THEN redraw()ing tears
  // every tile down and reloads it (a blank frame). 'All genes' needs no fetch (uses the inline total_counts).
  async function _ensureData(){
    if (window._exprGene){
      if (_store){
        // Wide layout (markers): read one marker column (or project the prefetched whole store) and join by
        // cell_id. Long layout (Xenium genes): range-read facets/expression.parquet by the sorted `gene` column.
        if (facets && facets.layout === 'wide'){
          window._facetMap = await _facetWideMap(datasetId, facets, window._exprGene);
        } else {
          window._facetMap = await _facetGeneMap(datasetId, facets, window._exprGene);
        }
        let mx = 1; window._facetMap.forEach(function(v){ if (v > mx) mx = v; }); window._geneMax = mx;
      } else {
        window._geneMax = _geneMaxInline(window._exprGene);
      }
    }
  }
  // Gene change while the overlay is already on: fetch the new gene, THEN repaint once.
  async function _recolor(){
    if (!(window._cellExprGrid && map.hasLayer(window._cellExprGrid))) return;
    await _ensureData();
    if (window._cellExprGrid && map.hasLayer(window._cellExprGrid)) window._cellExprGrid.redraw();
  }
  function _geneMaxInline(g){ let mx=1; if(!g) return mx;
    const vts=(window._cellExprGrid && window._cellExprGrid._vectorTiles)||{};
    for (const k in vts){ const fs=vts[k]._features||{}; for (const id in fs){ const p=fs[id].feature&&fs[id].feature.properties;
      if(p&&p.expression){ const v=_geneCountInline(p.expression,g); if(v>mx)mx=v; } } } return mx; }

  const _gf = document.getElementById('gene-filter');
  // LONG facets only: cell coloring follows the gene filter (a selected gene -> that gene's per-cell count,
  // range-read from the store; nothing selected -> the inline total_counts). For WIDE facets the #gene-filter
  // is the CELL-TYPE selector — it must NOT touch window._exprGene (a dedicated marker dropdown does that).
  if (!_isWide && _gf) _gf.addEventListener('change', function(){ window._exprGene = _gf.value || ''; _recolor(); });

  // WIDE facets: a DEDICATED marker dropdown (NOT the cell-type #gene-filter) drives the expression overlay.
  // Populated from the wide store's field names (== markers); on change the chosen marker becomes the active
  // _exprGene and the existing recolor runs (reusing _facetWideMap/_facetPrefetchAll). The whole wide store is
  // also prefetched eagerly so the per-cell marker HOVER (_withFacetMarkers) finds window._facetWide populated.
  let _mf = null;
  if (_isWide){
    const _names = Object.keys(facets.fields || {}).slice().sort();
    const _panel = document.getElementById('layer-panel');
    if (_names.length && _panel){
      const _div = document.createElement('div'); _div.className = 'panel-divider'; _panel.appendChild(_div);
      const _t = document.createElement('div'); _t.className = 'panel-title'; _t.textContent = 'Marker (Cell Expression)';
      _panel.appendChild(_t);
      _mf = document.createElement('select'); _mf.id = 'marker-filter';
      _mf.innerHTML = '<option value="">Select marker…</option>';
      _names.forEach(function(n){ const o = document.createElement('option'); o.value = n; o.textContent = n; _mf.appendChild(o); });
      const _markerFilterChange = function(){ window._exprGene = _mf.value || ''; _recolor(); };
      _mf.addEventListener('change', _markerFilterChange);
      _panel.appendChild(_mf);
    }
    if (facets.prefetch) _facetPrefetchAll(datasetId, facets);  // eager: hover is synchronous, store must be ready
  }
  const _exprSource = function(){ return (_isWide ? (_mf && _mf.value) : (_gf && _gf.value)) || ''; };

  const _tc = document.getElementById('layer-toggles');
  if (!_tc) return;
  const _w = document.createElement('label'); _w.className = 'layer-toggle';
  const _cb = document.createElement('input'); _cb.type = 'checkbox'; _cb.checked = false;
  _cb.addEventListener('change', async function(){
    if (_cb.checked) {
      window._exprGene = _exprSource();                  // WIDE: the marker dropdown; LONG: the gene filter
      await _ensureData();                               // fetch FIRST -> overlay renders once, correctly (no redraw flicker)
      if (_cb.checked) window._cellExprGrid.addTo(map);  // re-check: user may have toggled off during the fetch
    } else {
      map.removeLayer(window._cellExprGrid);
    }
  });
  const _sw = document.createElement('span'); _sw.className = 'layer-swatch'; _sw.style.background = 'linear-gradient(90deg,#00007f,#0000ff,#00ffff,#00ff00,#ffff00,#ff0000,#7f0000)';
  _w.appendChild(_cb); _w.appendChild(_sw); _w.appendChild(document.createTextNode('Cell Expression'));
  _tc.appendChild(_w);
}
function _rasterOf(m){
  if (m && m.raster) return m.raster;
  const b = (m && m.bounds_um) || [0,0,1,1]; const upp = (m && m.um_per_px) || 1;
  const sizeFromBounds = [Math.ceil((b[2]-b[0])/upp), Math.ceil((b[3]-b[1])/upp)];
  let mz = 0; (((m && m.vectors && m.vectors.layers) || [])).forEach(function(l){ mz = Math.max(mz, l.max_zoom||0); });
  // A z-stack or multichannel dataset carries `rasters` (no singular `raster`): its default asset (else the
  // first) gives the native max zoom, size and tile size, so a raster-only stack is not sized by its vectors.
  const rs = (m && m.rasters) || [];
  const dflt = rs.find(function(r){ return r.is_default; }) || rs[0];
  if (dflt) {
    return {image_size_px: dflt.image_size_px || sizeFromBounds, max_zoom: (dflt.max_zoom != null ? dflt.max_zoom : mz),
            tile_size: dflt.tile_size || 256, path: dflt.path};
  }
  return {image_size_px:sizeFromBounds, max_zoom:mz, tile_size:256, path:null};
}
// Over-zoom headroom for raster-only datasets: the map may zoom this many levels past the finest raster
// tiles (Leaflet upscales them, see maxNativeZoom), so a small image (a 256 px slice) can be enlarged.
const OVERZOOM = 3;
// Vector layers whose min_zoom exceeds their max_zoom are placeholders (a descriptor may need a
// vector_layers entry even when the dataset is raster-only): they get no tiles and set no zoom limit.
function _realLayers(m){
  return (((m && m.vectors && m.vectors.layers) || [])).filter(function(l){ return !(l.min_zoom > l.max_zoom); });
}
// viewer2d/js/main.js
import { LayerPanel } from "./LayerPanel.js";
import { InfoPanel } from "./InfoPanel.js";
import { PropertiesPanel } from "./PropertiesPanel.js";
import { matchingIds } from "./FeatureGroup.js";
import { loadDescriptor } from "./descriptor.js";
import { TileLoadCounter } from "./TileLoadCounter.mjs";
import { SelectValueCache } from "./SelectValueCache.mjs";
import { LoadingIndicator } from "./LoadingIndicator.js";

let map;
let metadata;
let vectorGridLayer;
let rasterLayer;
let hiddenLayers = new Set();
let hoveredFeatureId = null;
let geneColorMap = null;  // { gene_name → hex color }
let currentDatasetId = null;
let datasetLoad = 0;  // bumped by every loadDataset: a load whose token is no longer the latest drops its results

// The gene filter's value for the per-feature style rule: asked of the element once per turn, not
// once per feature (see SelectValueCache.mjs). One cache for the page; the element outlives datasets.
const _geneFilterValue = new SelectValueCache(document.getElementById("gene-filter"));

// --- Tile-loading indicator (non-blocking) ---
const _tileCounter = new TileLoadCounter();
const _tileIndicator = new LoadingIndicator(document.getElementById("tile-loading"));
window._tileLoadCounter = _tileCounter;      // exposed for the Playwright gate
window._tileLoadIndicator = _tileIndicator;
let _tilesRequested = 0, _tilesResolved = 0;
const _loadingLayers = new Set();            // GridLayers still mid-load
function _pushLoading() {
    _tileIndicator.update(_tileCounter.setOutstanding(Math.max(0, _tilesRequested - _tilesResolved)));
}
function _resetLoading() {
    _tilesRequested = 0; _tilesResolved = 0; _loadingLayers.clear();
    _tileIndicator.update(_tileCounter.reset());
}
// Aggregate GridLayer tile events (raster + vector) into ONE outstanding count. `tileerror`
// counts as resolved so an aborted tile can't strand the pill. When every wired layer has
// fired `load` (fully idle) we zero the tallies to reconcile any tiles dropped without a
// tileload/tileerror (fast pan-away).
// A stack's channel layers count too, also a slice still loading to replace one (as setUrl's reload did).
function _counted(layer) { return layer === rasterLayer || layer === vectorGridLayer || _isChannelLayer(layer); }
function _wireTileCounting(layer) {
    layer.on("loading", () => {
        if (!_counted(layer)) return;
        _loadingLayers.add(layer);
    });
    layer.on("tileloadstart", () => {
        if (!_counted(layer)) return;
        _tilesRequested++; _pushLoading();
    });
    layer.on("tileload", () => {
        if (!_counted(layer)) return;
        _tilesResolved++; _pushLoading();
    });
    layer.on("tileerror", () => {
        if (!_counted(layer)) return;
        _tilesResolved++; _pushLoading();
    });
    layer.on("load", () => {
        if (!_counted(layer)) return;
        _releaseLoading(layer);
    });
}
// Also for a layer that will never fire `load` (a dropped or replaced slice): once nothing counted is still
// loading, zeroing the tallies keeps the tiles it left unmatched from stranding the pill.
function _releaseLoading(layer) {
    _loadingLayers.delete(layer);
    if (_loadingLayers.size === 0) { _tilesRequested = 0; _tilesResolved = 0; }
    _pushLoading();
}

const BASE_URL = "";

// --- 2.5D multichannel + Z-slice controls (inert unless metadata.depth + metadata.rasters) ---
function _sliceTok(z) { return 'z' + String(z != null ? z : (window.__curZ || 0)).padStart(3, '0'); }
function _rasterUrl(id, m, ci, z) {
    if (m && m.rasters && m.rasters.length) {
        ci = ci | 0; if (ci < 0 || ci >= m.rasters.length) ci = 0;
        return `${BASE_URL}/tiles2d/${id}/` + m.rasters[ci].path.replace('{d}', _sliceTok(z));
    }
    return `${BASE_URL}/tiles2d/${id}/raster/{z}/{x}/{y}.png`;
}
function _vectorUrl(id, m) {
    var p = (m && m.vectors && m.vectors.path) || 'vectors/{z}/{x}/{y}.pbf';
    return `${BASE_URL}/tiles2d/${id}/` + (p.indexOf('{d}') >= 0 ? p.replace('{d}', _sliceTok()) : p);
}
// --- PMTiles archives: a tile pyramid packed in one file, read by HTTP byte ranges (vendored `pmtiles` reader).
function _isArchive(url) { return /\.pmtiles(\?|$)/.test(url); }
const _archives = new Map();
function _archiveFor(url) {
    let a = _archives.get(url);
    if (!a) { a = new pmtiles.PMTiles(url); _archives.set(url, a); }
    return a;
}
// Raster layers: an archive URL gets the reader's layer, anything else a plain tile-template layer.
function _rasterLayerFor(url, opts) {
    const layer = _isArchive(url) ? pmtiles.leafletRasterLayer(_archiveFor(url), opts) : L.tileLayer(url, opts);
    if (_isArchive(url)) {
        // The vendored layer calls `done` before the image has loaded; Leaflet's `load` (which the stack swap waits for) must follow the pixels.
        const make = layer.createTile;
        layer.createTile = function (coords, done) {
            return make.call(this, coords, function (err, el) {
                if (err || !el || !el.src || el.complete) return done(err, el);
                el.addEventListener('load', function () { done(undefined, el); }, { once: true });
                el.addEventListener('error', function () { done(undefined, el); }, { once: true });
            });
        };
    }
    layer._mudmUrl = url;
    return layer;
}
// Vector layers: the bundled VectorGrid fetches `{z}/{x}/{y}` templates with the global fetch, so a
// `pmtiles://<archive>/{z}/{x}/{y}` template is answered here from the archive; other URLs pass untouched.
const PMTILES_SCHEME = 'pmtiles://';
function _installArchiveFetch() {
    if (window._mudmArchiveFetch) return;
    window._mudmArchiveFetch = true;
    const realFetch = window.fetch.bind(window);
    window.fetch = async function (input, init) {
        const url = String(input instanceof Request ? input.url : input);
        if (!url.startsWith(PMTILES_SCHEME)) return realFetch(input, init);
        const parts = url.slice(PMTILES_SCHEME.length).split('/');
        const tail = parts.splice(-3);
        const zxy = tail.map(function (t) { return /^\d+$/.test(t) ? parseInt(t, 10) : NaN; });
        if (tail.length < 3 || zxy.some(Number.isNaN)) return new Response(null, { status: 404 });
        let result;
        try {
            result = await _archiveFor(parts.join('/')).getZxy(zxy[0], zxy[1], zxy[2]);
        } catch (e) {
            console.warn('PMTiles archive unreadable:', e);
            return new Response(null, { status: 404 });
        }
        if (!result) return new Response(null, { status: 404 });
        return new Response(result.data, { status: 200, headers: { 'Content-Type': 'application/x-protobuf' } });
    };
}
_installArchiveFetch();
function _vectorTemplate(url) { return _isArchive(url) ? PMTILES_SCHEME + url + '/{z}/{x}/{y}' : url; }
// --- Stack channels: every checked channel is its own tile layer in its own pane, tinted by an SVG colour
// matrix and screen-blended over the others, so several channels read as one additive overlay.
const _TINTS = ['#ffffff', '#00ffff', '#ff00ff', '#ffff00', '#00ff00', '#ff0000', '#0000ff'];  // white, then the palette
let _stack = null;          // { id, m } of the stack on show; null for a flat dataset
let _chans = [];            // per raster asset of the stack: { on, tint (index into _TINTS), opacity 0-100, layer }
let _rasterOpts = null;     // loadDataset's raster layer options; every channel layer starts from them
let _rasterHidden = false;  // the layer panel's raster toggle, for a stack
function _isStack(m) { return !!(m && m.depth && m.rasters); }
function _chPaneName(i) { return 'ch-' + i; }
function _chPane(i) {
    const p = map.getPane(_chPaneName(i)) || map.createPane(_chPaneName(i));  // Leaflet keeps panes: reuse them
    p.style.zIndex = String(100 + Math.min(i, 99));  // under the tile pane (200), so the vector grids stay on top
    p.style.mixBlendMode = 'screen';
    p.style.display = _rasterHidden ? 'none' : '';
    return p;
}
// Leaflet fades each loaded tile in from opacity 0 over 200 ms, in JS on the tile's inline style (no CSS
// transition to switch off). A channel's new slice is shown only once loaded, so the fade would only dim it:
// channel layers carry `ch-layer`, and this rule keeps their tiles opaque. Added once per page.
function _injectChannelStyle() {
    if (document.getElementById('channel-style')) return;
    const st = document.createElement('style');
    st.id = 'channel-style';
    st.textContent = '.ch-layer .leaflet-tile { opacity: 1 !important; }';
    document.head.appendChild(st);
}
// One hidden <svg> holds a filter per channel. Not display:none, which can switch the filters off.
function _injectTints(n) {
    _injectChannelStyle();
    const old = document.getElementById('channel-tints');
    if (old) old.remove();
    const NS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('id', 'channel-tints');
    svg.setAttribute('width', '0'); svg.setAttribute('height', '0'); svg.setAttribute('aria-hidden', 'true');
    svg.style.position = 'absolute';
    for (let i = 0; i < n; i++) {
        const f = document.createElementNS(NS, 'filter');
        f.setAttribute('id', 'tint-' + i);
        f.setAttribute('color-interpolation-filters', 'sRGB');  // scale the stored grey, not linear light (no banding)
        // An explicit region in user space: the default one is relative to the element's box, which is 0x0 on a
        // Leaflet pane, and some browsers then paint nothing. Leaflet's layer points stay far inside this one.
        f.setAttribute('filterUnits', 'userSpaceOnUse');
        f.setAttribute('x', '-100000'); f.setAttribute('y', '-100000');
        f.setAttribute('width', '200000'); f.setAttribute('height', '200000');
        const cm = document.createElementNS(NS, 'feColorMatrix');
        cm.setAttribute('type', 'matrix');
        f.appendChild(cm);
        svg.appendChild(f);
    }
    document.body.appendChild(svg);
}
function _applyTint(i) {
    const hex = _TINTS[_chans[i].tint];
    const rgb = [1, 3, 5].map(function (k) { return parseInt(hex.substr(k, 2), 16) / 255; });
    const f = document.getElementById('tint-' + i);
    // Grey in, colour out: the input's red (its grey value) scaled by the colour's r, g and b; alpha kept.
    if (f) f.firstChild.setAttribute('values', rgb[0] + ' 0 0 0 0  ' + rgb[1] + ' 0 0 0 0  ' + rgb[2] + ' 0 0 0 0  0 0 0 1 0');
    // White leaves grey as it is, so it gets no filter: a lone default channel renders exactly as before.
    map.getPane(_chPaneName(i)).style.filter = hex === '#ffffff' ? '' : 'url(#tint-' + i + ')';
}
function _chUrl(i, z) { return _rasterUrl(_stack.id, _stack.m, i, z); }
function _chNew(i) {
    const l = _rasterLayerFor(_chUrl(i), L.extend({}, _rasterOpts,
        { pane: _chPaneName(i), opacity: _chans[i].opacity / 100, className: 'ch-layer' }));
    _wireTileCounting(l);
    return l;
}
function _isChannelLayer(layer) {
    if (_chans.some(function (c) { return c.layer === layer; })) return true;
    if (_pending) { for (const l of _pending.layers.values()) { if (l === layer) return true; } }
    return false;
}
function _chShow(i) {
    const c = _chans[i];
    c.on = true;
    if (c.layer) return;
    c.layer = _chNew(i);  // registered before addTo, so its first tiles already count for the pill
    c.layer.addTo(map);
    if (!_pending) _prefetch();  // with a step in flight, its landing prefetches
}
// Unchecking empties the channel's pane: the layer on show and a slice still loading.
function _chHide(i) {
    const c = _chans[i], gone = [];
    c.on = false;
    if (c.layer) { gone.push(c.layer); c.layer = null; }
    if (_pending && _pending.layers.has(i)) {
        gone.push(_pending.layers.get(i)); _pending.layers.delete(i); _pending.waiting.delete(i);
    }
    gone.forEach(function (l) { map.removeLayer(l); _releaseLoading(l); });
    if (_pending) _landIfReady();  // the step in flight may have been waiting for this channel only
    else _prefetch();
}
function _chOpacity(i, pct) {
    _chans[i].opacity = pct;
    [_chans[i].layer, _pending && _pending.layers.get(i)].forEach(function (l) { if (l) l.setOpacity(pct / 100); });
}
// Double-buffered slice step for all checked channels together. setUrl would clear every tile and refetch
// from blank, a flicker on every slider step. Each checked channel gets a hidden layer for the target slice.
// The moment every new layer has fired `load`, each channel swaps old for new in one synchronous step: no
// frame shows neither, and none shows both (a channel below full opacity would brighten where they overlap).
// Channel tiles skip Leaflet's fade-in (_injectChannelStyle), so they are fully opaque at `load`. A newer step
// drops the one still pending.
let _pending = null;              // the step in flight: { layers: Map(channel -> layer), waiting: Set(channel), timer }
const _SLICE_FALLBACK_MS = 2000;  // `load` never comes when no tile is in view or a request hangs: land anyway
function _dropPending() {
    const p = _pending;
    if (!p) return;
    _pending = null;
    clearTimeout(p.timer);
    p.layers.forEach(function (l) { map.removeLayer(l); _releaseLoading(l); });  // they will never fire `load`
}
function _land() {
    const p = _pending;
    _pending = null;
    clearTimeout(p.timer);
    p.layers.forEach(function (l, i) {
        const prev = _chans[i].layer;
        _chans[i].layer = l;
        l.getContainer().style.visibility = '';
        if (prev) { map.removeLayer(prev); _releaseLoading(prev); }  // a pan may have left it mid-load
    });
    _prefetch();
}
// Every new layer has loaded, or the channels still waited for were unchecked.
function _landIfReady() { if (_pending && _pending.waiting.size === 0) _land(); }
function _swapStack() {
    _dropPending();
    const todo = [];
    _chans.forEach(function (c, i) { if (c.on && c.layer && c.layer._mudmUrl !== _chUrl(i)) todo.push(i); });
    if (!todo.length) { _prefetch(); return; }  // stepped back to the slice on show: restore its neighbours
    const p = { layers: new Map(), waiting: new Set(todo), timer: null };
    _pending = p;
    todo.forEach(function (i) {
        const next = _chNew(i);
        p.layers.set(i, next);
        next.once('load', function () { if (_pending === p) { p.waiting.delete(i); _landIfReady(); } });
        next.addTo(map);
        next.getContainer().style.visibility = 'hidden';
    });
    // Only now that the new layers have asked for their tiles, so a prefetch still in flight can serve them.
    _dropPrefetch();
    p.timer = setTimeout(function () { if (_pending === p) _land(); }, _SLICE_FALLBACK_MS);
}
// Prefetch: hidden layers for the slices next to the one on show, so the next step's tiles come from the
// browser's cache. They sit in a pane that is never drawn, are not counted for the loading pill, and are
// dropped once the next step's layers exist, or at a dataset switch.
const _PREFETCH_SPAN = 1;          // slices each side of the one on show; keep it at 2 or less, requests grow with it
const _PREFETCH_MAX_CHANNELS = 4;  // with more checked channels than this, nothing is prefetched
let _prefetched = [];
function _dropPrefetch() {
    _prefetched.forEach(function (l) { map.removeLayer(l); });
    _prefetched = [];
}
function _prefetch() {
    const want = [];
    const on = _chans.map(function (c, i) { return c.on ? i : -1; }).filter(function (i) { return i >= 0; });
    if (_stack && on.length && on.length <= _PREFETCH_MAX_CHANNELS) {
        const z = window.__curZ || 0, last = (_stack.m.depth.slice_count || 1) - 1;
        on.forEach(function (i) {
            for (let d = -_PREFETCH_SPAN; d <= _PREFETCH_SPAN; d++) {
                if (d && z + d >= 0 && z + d <= last) want.push(_chUrl(i, z + d));
            }
        });
    }
    // Keep the layers still wanted (no second request for a tile on its way), drop the rest, add the new ones.
    const kept = _prefetched.filter(function (l) {
        if (want.indexOf(l._mudmUrl) >= 0) return true;
        map.removeLayer(l);
        return false;
    });
    if (want.length) {
        const pane = map.getPane('ch-prefetch') || map.createPane('ch-prefetch');
        pane.style.display = 'none';  // its tiles still load; they are just never drawn
    }
    want.forEach(function (u) {
        if (kept.some(function (l) { return l._mudmUrl === u; })) return;
        const l = _rasterLayerFor(u, L.extend({}, _rasterOpts, { pane: 'ch-prefetch' }));
        l.addTo(map);
        kept.push(l);
    });
    _prefetched = kept;
}
// Dataset switch: nothing of the previous stack may stay. Leaflet cannot remove panes, so the channel panes
// stay, emptied and with their styles cleared; the tint <svg> goes.
function _dropStack() {
    _dropPending();
    _dropPrefetch();
    _chans.forEach(function (c) { if (c.layer) map.removeLayer(c.layer); });
    _chans = []; _stack = null; _rasterHidden = false;
    for (let i = 0, p; (p = map.getPane(_chPaneName(i))); i++) {
        p.style.filter = ''; p.style.mixBlendMode = ''; p.style.display = '';
    }
    const svg = document.getElementById('channel-tints');
    if (svg) svg.remove();
}
// LayerPanel keeps the object it is given and calls setOpacity(0 or 1) on it. A flat dataset has one raster
// layer; for a stack the toggle hides or shows every channel pane, and each channel keeps its own opacity.
const _rasterHandle = {
    setOpacity(o) {
        if (rasterLayer) rasterLayer.setOpacity(o);
        _rasterHidden = !o;
        _chans.forEach(function (c, i) { const p = map.getPane(_chPaneName(i)); if (p) p.style.display = _rasterHidden ? 'none' : ''; });
    },
};
let _zCtrl = null;   // the current dataset's Z/channel control (one at a time; replaced on every switch)
function _init25DControls(m, map, id) {
    window._map = map;                          // debug / Playwright hook (all datasets)
    // Drop the previous dataset's control first, also when the new dataset is not a stack: otherwise a
    // second slider appears, and listeners looked up by id attach to the first one. Removing the control
    // removes its elements and their listeners, so the old closure can no longer drive the current layers.
    if (_zCtrl) { map.removeControl(_zCtrl); _zCtrl = null; }
    if (!_isStack(m)) return;                   // no-op for normal single-plane 2D datasets
    // Small-image edge case: _clamp_min_zoom_to_data can leave minZoom > maxZoom (a small image's fit
    // zoom exceeds the raster native max) → blank map. Give overzoom headroom so tiles render + zoom-in works.
    // Small-image fix: _clamp_min_zoom_to_data leaves the map at a fractional fit-zoom (e.g. 2.15) that
    // exceeds the native tile max. That makes tile grids hide (zoom > their maxZoom) OR request a fractional
    // {z} (→404) — including the lazily-created Cell-Expression overlay grid. Snap the map to the INTEGER
    // native zoom and cap zoom-in there so EVERY grid (raster, outlines, cell-expr) requests integer tiles.
    var _nat = Math.max(0, Math.round(map.getMinZoom()));
    // Finest zoom the tiles ACTUALLY support (from metadata), NOT the fit zoom. For a small image the fit
    // ≈ the native max so capping zoom-in at the fit was harmless; for a large one (merscope 89k×61k,
    // max_zoom 9) the fit is ~3 and capping there wrongly blocked zoom-in. Cap zoom-in at the data max.
    // The raster max comes from the same source as loadDataset's rasterMaxZoom (the default raster asset via
    // _rasterOf), so the map's max zoom can never exceed the raster layer's.
    var _dmax = _rasterOf(m).max_zoom || 0;
    var _real = _realLayers(m);
    if (_real.length) { _real.forEach(function (l) { _dmax = Math.max(_dmax, l.max_zoom || 0); }); }
    else { _dmax += OVERZOOM; }                 // raster-only stack: the same over-zoom loadDataset gave the raster layer
    if (!_dmax) { _dmax = _nat; }
    map.setMinZoom(Math.max(0, _nat - 2));      // allow zoom-out (padding) in integer steps
    map.setMaxZoom(_dmax);                       // allow zoom-IN to the finest available tiles
    map.setZoom(Math.min(_nat, _dmax));          // start framed at the fit (never past the data max)
    window.__curZ = Math.floor((m.depth.slice_count || 1) / 2); // start mid-stack (dense tissue)
    // The default channel (the nuclear 405 one when present, else the first) starts checked and white, so the
    // stack opens as it did with one grey channel; the other channels take the palette in order.
    var nuc = m.rasters.findIndex(function (r) { return String(r.id) === '405'; });
    var first = nuc >= 0 ? nuc : 0, rank = 0;
    _stack = { id: id, m: m };
    _chans = m.rasters.map(function (r, i) {
        return { on: i === first, tint: i === first ? 0 : 1 + (rank++ % (_TINTS.length - 1)), opacity: 100, layer: null };
    });
    _injectTints(_chans.length);
    _chans.forEach(function (c, i) { _chPane(i); _applyTint(i); });
    var refresh = function () {
        // Belt and braces: the control (and so these listeners) is removed on a switch, but a stale call
        // must still never point the current layers at this dataset's tiles.
        if (id !== currentDatasetId) return;
        _swapStack();
        if (vectorGridLayer && vectorGridLayer.setUrl) vectorGridLayer.setUrl(_vectorTemplate(_vectorUrl(id, m)));
        if (window._cellExprGrid && window._cellExprGrid.setUrl) window._cellExprGrid.setUrl(_vectorTemplate(_vectorUrl(id, m)));
    };
    var ctrl = L.control({ position: 'topleft' });   // topleft (under zoom); bottomleft is the InfoPanel
    ctrl.onAdd = function () {
        var d = L.DomUtil.create('div', 'zslice-ctrl');
        d.style.cssText = 'background:rgba(0,0,0,0.65);color:#fff;padding:6px 8px;border-radius:4px;font:12px sans-serif;';
        d.innerHTML = 'Z <input id="z-sl" type="range" min="0" max="' + ((m.depth.slice_count || 1) - 1) +
            '" value="' + window.__curZ + '" style="vertical-align:middle"> <span id="z-lab">' + window.__curZ + '</span>';
        _chans.forEach(function (c, i) { d.appendChild(_chRow(m.rasters[i], i)); });
        L.DomEvent.disableClickPropagation(d);
        // Bind to this control's own elements, not document.getElementById: the ids are the same for every
        // dataset, and a lookup by id would find whichever control came first.
        d.querySelector('#z-sl').addEventListener('input', function (e) {
            window.__curZ = +e.target.value; d.querySelector('#z-lab').textContent = e.target.value; refresh();
        });
        return d;
    };
    ctrl.addTo(map);
    _zCtrl = ctrl;
    // setupVectorLayer built the grid before the mid-stack slice was chosen; it shows nothing yet, so setUrl
    // costs no flicker here. The default channel's layer is created at that slice directly.
    if (vectorGridLayer && vectorGridLayer.setUrl) vectorGridLayer.setUrl(_vectorTemplate(_vectorUrl(id, m)));
    _chShow(first);
}
// Cursor readout (bottom right): column and row at full resolution, millimetres and, for a stack, the slice.
// Display only. One at a time; the handler goes with the control so it never reads another dataset's scale.
let _readoutCtrl = null;
let _readoutHandler = null;
function _setupReadout(m, map, rasterMaxZoom, umPerPx) {
    if (_readoutHandler) { map.off('mousemove', _readoutHandler); _readoutHandler = null; }
    if (_readoutCtrl) { map.removeControl(_readoutCtrl); _readoutCtrl = null; }
    var ctrl = L.control({ position: 'bottomright' });
    var box = null;
    ctrl.onAdd = function () {
        box = L.DomUtil.create('div', 'coord-readout');
        box.id = 'coord-readout';
        box.style.cssText = 'background:rgba(0,0,0,0.65);color:#fff;padding:6px 8px;border-radius:4px;font:12px sans-serif;';
        box.textContent = '\u2014';
        return box;
    };
    ctrl.addTo(map);
    _readoutCtrl = ctrl;
    var stack = !!(m.depth && m.depth.slice_count > 1);
    _readoutHandler = function (e) {
        var p = map.project(e.latlng, rasterMaxZoom);
        var t = Math.floor(p.x) + ', ' + Math.floor(p.y) + ' px \u00b7 ' +
            (p.x * umPerPx / 1000).toFixed(2) + ', ' + (p.y * umPerPx / 1000).toFixed(2) + ' mm';
        if (stack) t += ' \u00b7 slice ' + window.__curZ;
        box.textContent = t;
    };
    map.on('mousemove', _readoutHandler);
}
// One control row per channel: checkbox, colour swatch (click to cycle the colours), name and opacity slider.
function _chRow(r, i) {
    var c = _chans[i];
    var live = function () { return _chans[i] === c; };  // a removed control's row must not drive a later stack
    var row = L.DomUtil.create('div', 'ch-row');
    row.dataset.ch = String(i);
    row.style.cssText = 'display:flex;align-items:center;gap:5px;margin-top:4px;';
    var on = L.DomUtil.create('input', 'ch-on', row);
    on.type = 'checkbox'; on.checked = c.on;
    var sw = L.DomUtil.create('span', 'ch-swatch', row);
    sw.title = 'Click to change the colour';
    sw.style.cssText = 'display:inline-block;width:12px;height:12px;border-radius:2px;cursor:pointer;' +
        'border:1px solid rgba(255,255,255,0.6);background:' + _TINTS[c.tint];
    var name = L.DomUtil.create('span', 'ch-name', row);
    name.textContent = r.name != null ? r.name : String(i);  // descriptor text: never as HTML
    // An asset's optional `description` (a per-channel detail) is the row's tooltip and, cut to about 40
    // characters, a grey note after the name. Code points, not UTF-16 units, so the cut never splits one.
    var desc = typeof r.description === 'string' ? r.description.trim() : '';
    if (desc) {
        row.title = desc;
        var chars = Array.from(desc);
        var note = L.DomUtil.create('span', 'ch-desc', row);
        note.textContent = chars.length > 40 ? chars.slice(0, 39).join('') + '…' : desc;
        note.style.cssText = 'color:#a0aec0;white-space:nowrap;';
    }
    var op = L.DomUtil.create('input', 'ch-op', row);
    op.type = 'range'; op.min = '0'; op.max = '100'; op.value = String(c.opacity); op.title = 'Opacity';
    op.style.width = '70px';
    on.addEventListener('change', function () { if (!live()) return; if (on.checked) _chShow(i); else _chHide(i); });
    sw.addEventListener('click', function () {
        if (!live()) return;
        c.tint = (c.tint + 1) % _TINTS.length; sw.style.background = _TINTS[c.tint]; _applyTint(i);
    });
    op.addEventListener('input', function () { if (live()) _chOpacity(i, +op.value); });
    return row;
}


async function loadDatasets() {
    const resp = await fetch(`${BASE_URL}/tiles2d/datasets.json`);
    const datasets = await resp.json();
    const select = document.getElementById("dataset-select");
    select.innerHTML = "";
    datasets.forEach((ds) => {
        const opt = document.createElement("option");
        opt.value = ds.id;
        opt.textContent = ds.name;
        select.appendChild(opt);
    });
    // Honor ?dataset=<id> (catalogue deep-link) as the initial load; hide the dropdown when
    // deep-linked (selection is the linking page's job). No/unknown ?dataset= → first dataset +
    // dropdown stays for standalone browsing. loadDataset() guards duplicate ids, so the deep-link
    // shim's 'change' is a no-op — no race / double-load.
    select.addEventListener("change", () => loadDataset(select.value));
    if (datasets.length > 0) {
        const wantedId = new URLSearchParams(location.search).get("dataset");
        const wanted = wantedId ? datasets.find((d) => d.id === wantedId) : null;
        const initial = wanted || datasets[0];
        select.value = initial.id;
        if (wanted) {
            const box = document.getElementById("dataset-selector");
            if (box) box.style.display = "none";
        }
        await loadDataset(initial.id);
    }
}

async function loadDataset(datasetId) {
    if (datasetId === currentDatasetId) return;  // ignore duplicate re-selects (deep-link shim's 'change')
    currentDatasetId = datasetId;
    const load = ++datasetLoad;
    PropertiesPanel.clear();  // hidden and emptied on every switch, before the next descriptor is awaited
    _resetLoading();  // new dataset → drop any stale in-flight tallies
    // Consume the muDM TileModel (tilejson.json); metadata.json is a transition fallback. `vm.meta` is
    // the metadata-shaped view the raster/2.5D/facet machinery reads — one descriptor, one fetch.
    const vm = await loadDescriptor(BASE_URL, datasetId);
    // The user switched datasets while this descriptor loaded (A -> B, or A -> B -> A): drop it, so the panel and
    // the layers never show a dataset that is no longer selected; the latest load does the work.
    if (load !== datasetLoad) return;
    metadata = vm.meta;
    if (metadata.properties) PropertiesPanel.show(metadata.properties);

    if (rasterLayer) { map.removeLayer(rasterLayer); rasterLayer = null; }
    _dropStack();  // the previous stack's channel layers, loading or fading out included, must not stay
    if (vectorGridLayer) { map.removeLayer(vectorGridLayer); }
    // Again after the removals: a layer removed mid-load (a pan, or a channel checked during the awaits above)
    // never fires `load`, and its tiles would keep the pill up.
    _resetLoading();
    hiddenLayers.clear();
    hoveredFeatureId = null;
    hoveredLineIds = [];

    // Load gene colormap if available
    geneColorMap = null;
    try {
        const cmResp = await fetch(`${BASE_URL}/tiles2d/${datasetId}/gene_colormap.json`);
        if (cmResp.ok) {
            const cm = await cmResp.json();
            geneColorMap = {};
            for (const [catName, catDef] of Object.entries(cm.categories)) {
                for (const gene of catDef.genes) {
                    geneColorMap[gene] = catDef.color;
                }
            }
            geneColorMap._default = cm.default_color || "#888888";
            geneColorMap._categories = cm.categories;
        }
    } catch (_) {}
    if (load !== datasetLoad) return;  // switched again while the colormap loaded

    const umPerPx = metadata.um_per_px;
    const [imgW, imgH] = _rasterOf(metadata).image_size_px;
    const rasterMaxZoom = _rasterOf(metadata).max_zoom;

    const southWest = map.unproject([0, imgH], rasterMaxZoom);
    const northEast = map.unproject([imgW, 0], rasterMaxZoom);
    const imageBounds = L.latLngBounds(southWest, northEast);

    // A descriptor without `bounds` (a raster-only dataset) spans its raster: size x um_per_px.
    const [bxMin, byMin, bxMax, byMax] = metadata.bounds_um || [0, 0, imgW * umPerPx, imgH * umPerPx];
    const dataSW = map.unproject([bxMin / umPerPx, byMax / umPerPx], rasterMaxZoom);
    const dataNE = map.unproject([bxMax / umPerPx, byMin / umPerPx], rasterMaxZoom);
    const dataBounds = L.latLngBounds(dataSW, dataNE);

    // Raster-only (no real vector layer): the raster sets the limits and may be over-zoomed OVERZOOM levels
    // past its native max (Leaflet upscales the maxNativeZoom tiles). With real vector layers the limits are
    // unchanged. Neither path takes Math.max over an empty list, which would give -Infinity and no tiles.
    const realLayers = _realLayers(metadata);
    const rasterOnly = realLayers.length === 0;
    const vectorMaxZoom = rasterOnly ? rasterMaxZoom : Math.max(...realLayers.map(l => l.max_zoom));
    const mapMaxZoom = rasterOnly ? rasterMaxZoom + OVERZOOM : Math.max(rasterMaxZoom, vectorMaxZoom);
    _rasterOpts = {
        minZoom: 0,
        maxNativeZoom: rasterMaxZoom,
        maxZoom: rasterOnly ? mapMaxZoom : vectorMaxZoom,
        tileSize: _rasterOf(metadata).tile_size || 256,
        noWrap: true,
        bounds: imageBounds,
    };
    // A stack gets one layer per checked channel from _init25DControls, once its zoom and slice are set.
    if (!_isStack(metadata)) {
        rasterLayer = _rasterLayerFor(_rasterUrl(datasetId, metadata), _rasterOpts);
        _wireTileCounting(rasterLayer);
        rasterLayer.addTo(map);
    }

    map.fitBounds(dataBounds);
    // muDM-min-zoom: frame the tissue at the fractional data-fit zoom + floor minZoom there, so
    // zoom-out can't reveal the empty black margin of the square tile world around the slide.
    // Compute the fractional fit by briefly disabling zoomSnap, then RESTORE it (integer zoom
    // interaction — leaving zoomSnap:0 on would thrash/flicker the canvas expression overlay).
    const _zs = map.options.zoomSnap; map.options.zoomSnap = 0;
    const _fitZoom = map.getBoundsZoom(dataBounds); map.options.zoomSnap = _zs;
    if (isFinite(_fitZoom)) { map.setMinZoom(_fitZoom); map.setZoom(_fitZoom); }
    map.setMaxBounds(dataBounds.pad(0.2));
    map.setMaxZoom(mapMaxZoom);  // muDM-cap-maxzoom: block zoom past available tiles (plus over-zoom when raster-only)

    if (rasterOnly) {
        vectorGridLayer = null;  // no vector tiles to fetch; LayerPanel hides the feature filter without a grid
    } else {
        setupVectorLayer(datasetId, imageBounds, vectorMaxZoom);
    }
    LayerPanel.init(metadata, _rasterHandle, vectorGridLayer, hiddenLayers, datasetId);
    _init25DControls(metadata, map, datasetId);
    _setupReadout(metadata, map, rasterMaxZoom, umPerPx);
    _setupCellExpressionLayer(datasetId, imageBounds, vectorMaxZoom);  // facet-store join overlay + toggle
    _updateZoomUI();  // initialize the zoom readout + per-layer badges for the freshly-built panel
}

// Reflect the current tile zoom in the layer panel: a "Zoom z / max" readout plus per-layer presence
// badges that grey out when the current zoom is below a layer's min_zoom (i.e. it isn't rendered yet).
// DOM-driven (reads elements LayerPanel builds), so a single persistent zoomend handler covers every
// dataset. `Math.round(map.getZoom())` is the tile z VectorGrid actually requests (== `coords.z`), so
// the badge active-state matches the display gate exactly.
function _updateZoomUI() {
    if (!map || !metadata) return;
    const z = Math.round(map.getZoom());
    const rmax = (_rasterOf(metadata) && _rasterOf(metadata).max_zoom) ||
        Math.max(0, ...metadata.vectors.layers.map((l) => l.max_zoom || 0));  // 0, never -Infinity, with no layers
    const readout = document.getElementById("zoom-readout");
    if (readout) readout.textContent = `Zoom ${z} / ${rmax}`;
    document.querySelectorAll(".layer-badge").forEach((b) => {
        const mz = parseInt(b.dataset.minZoom || "0", 10);
        const active = z >= mz;
        b.style.opacity = active ? "1" : "0.4";
        b.style.color = active ? "#63b3ed" : "#718096";
    });
}

function setupVectorLayer(datasetId, imageBounds, maxZoom) {
    const layerLookup = {};
    for (const layerDef of metadata.vectors.layers) {
        layerLookup[layerDef.id] = layerDef;
    }

    const styles = {};
    for (const layerDef of metadata.vectors.layers) {
        styles[layerDef.id] = function (properties, zoom) {
            // Per-layer display floor: below the layer's declared min_zoom, skip the feature entirely.
            // Returning [] makes VectorGrid `continue` (no path created/painted) — cheaper than an
            // invisible style, and it makes each layer's metadata min_zoom AUTHORITATIVE for display
            // (e.g. transcripts wait for max_zoom-1) independent of what the tiler baked into low-zoom
            // tiles. `zoom` is the TILE's z, so this is robust to the fractional map zoom set by the
            // min-zoom-clamp patch.
            if (zoom < (layerDef.min_zoom || 0)) {
                return [];
            }
            if (hiddenLayers.has(layerDef.id)) {
                return { opacity: 0, fillOpacity: 0, radius: 0, weight: 0 };
            }
            // _muDMpolyfilter: hide non-matching cells (polygons) by cell_type — ONLY for datasets
            // whose cells carry a category (CODEX/segmentation). A category-less cell (e.g. Xenium,
            // where the dropdown is a GENE filter for transcripts) must be left untouched, else the
            // gene filter wrongly blanks the cell boundaries.
            const filterValue = _geneFilterValue.value;
            if (layerDef.type === "polygon" && filterValue) {
                const _cv = properties.cell_type || properties.cluster || properties.class || properties.category;
                if (_cv != null && _cv !== filterValue) {
                    return { opacity: 0, fillOpacity: 0, radius: 0, weight: 0 };
                }
            }
            // Gene filter: hide non-matching transcripts
            if (layerDef.type === "point" && filterValue) {
                if (properties.gene_name !== filterValue) {
                    return { opacity: 0, fillOpacity: 0, radius: 0, weight: 0 };
                }
            }
            // Color-by-gene for transcripts
            if (layerDef.type === "point" && geneColorMap && properties.gene_name) {
                // Check category filter
                if (window._hiddenGeneCategories && window._hiddenGeneCategories.size > 0) {
                    const cat = (window._geneCategoryMap && window._geneCategoryMap[properties.gene_name]) || "Other";
                    if (window._hiddenGeneCategories.has(cat)) {
                        return { opacity: 0, fillOpacity: 0, radius: 0, weight: 0 };
                    }
                }
                const color = geneColorMap[properties.gene_name] || geneColorMap._default;
                return {
                    radius: 5, weight: 1,
                    color: color, fillColor: color,
                    fillOpacity: 0.7, fill: true,
                    interactive: true,
                };
            }
            if (geneColorMap) {
                const _muDMcat = properties.cell_type || properties.cluster || properties.class || properties.category || properties.gene_name;
                if (_muDMcat && geneColorMap[_muDMcat]) {
                    if (window._hiddenGeneCategories && window._hiddenGeneCategories.has(_muDMcat)) {
                        return { opacity: 0, fillOpacity: 0, radius: 0, weight: 0 };
                    }
                    const _c = geneColorMap[_muDMcat];
                    return { color: _c, fillColor: _c, weight: 1, fillOpacity: 0.45, fill: true, radius: 4, interactive: true };
                }
            }
            return getLayerStyle(layerDef);
        };
    }

    // Tile-request floor: don't fetch vector tiles below the EARLIEST layer's declared min_zoom.
    // Keeps full-fidelity geometry (no simplification) but stops the viewer brute-force-loading the
    // heavy low-zoom tiles of huge datasets (e.g. MERSCOPE's ~5.5 gigapixel image → 11-21 MB z2 cell
    // tiles); the raster is the overview there and full-detail cells load on zoom-in. Default 0 (=
    // unchanged) for the common case where a layer is visible from z0.
    const gridMinZoom = Math.min(...metadata.vectors.layers.map((l) => l.min_zoom || 0));

    vectorGridLayer = L.vectorGrid.protobuf(
        _vectorTemplate(_vectorUrl(datasetId, metadata)),
        {
            vectorTileLayerStyles: styles,
            interactive: true,
            // Canvas renderer (not the default SVG): heavy datasets put 10k–100k+ full-fidelity polygons in
            // view (81k SVG <path> nodes at z6 on a Prime 5K breast slide) — SVG creates one DOM node per
            // feature, which is what freezes/locks the tab and forbids low zooms. Canvas draws to a single
            // element (no DOM bloat), so cells can render far earlier and stay responsive. Interactivity +
            // setFeatureStyle recolor are supported by VectorGrid's canvas.tile renderer.
            rendererFactory: L.canvas.tile,
            maxZoom: maxZoom,
            minZoom: gridMinZoom,
            bounds: imageBounds,
            // Every feature needs an ID for restyleAll() to work.
            // Polygons use layer_type + cell_id (cross-tile highlight).
            // Points get a unique counter ID.
            getFeatureId: (() => {
                let counter = 0;
                return (f) => {
                    if (f.properties.cell_id) {
                        return f.properties.layer_type + "_" + f.properties.cell_id;
                    }
                    return "_pt_" + (counter++);
                };
            })(),
        }
    );

    vectorGridLayer.on("mouseover", (e) => {
        const props = e.layer.properties;
        const def = layerLookup[props.layer_type] || {};
        InfoPanel.show(_withFacets(props), def);

        // Cross-tile polygon highlight
        const fid = props.cell_id
            ? props.layer_type + "_" + props.cell_id
            : null;
        if (fid && def.type === "polygon") {
            hoveredFeatureId = fid;
            vectorGridLayer.setFeatureStyle(fid, {
                weight: 2,
                color: def.color,
                fillOpacity: 0.3,
                fillColor: def.color,
                fill: true,
                opacity: 1,
                interactive: true,
            });
        }
        // Whole-feature line highlight: every part sharing the feature_id lights up together
        if (def.type === "line" && props.feature_id != null) {
            highlightLineFeature(def, props);
        }
    });

    vectorGridLayer.on("mouseout", () => {
        InfoPanel.clear();
        if (hoveredFeatureId) {
            vectorGridLayer.resetFeatureStyle(hoveredFeatureId);
            hoveredFeatureId = null;
        }
        unhighlightLineFeature();
    });

    vectorGridLayer.on("click", (e) => {
        const props = e.layer.properties;
        const def = layerLookup[props.layer_type] || {};
        InfoPanel.pin(_withFacets(props), def);
    });

    _wireTileCounting(vectorGridLayer);
    vectorGridLayer.addTo(map);
}

// Whole-feature line hover. Line parts have unique renderer ids (VectorGrid keeps one entry per id), so the
// parts of one feature are found by walking the loaded tiles' features and matching layer_type + feature_id.
let hoveredLineIds = [];
function highlightLineFeature(def, props) {
    unhighlightLineFeature();
    const idToProps = {};
    const vts = vectorGridLayer._vectorTiles || {};
    for (const k in vts) {
        const fs = vts[k]._features || {};
        for (const id in fs) idToProps[id] = fs[id].feature && fs[id].feature.properties;
    }
    hoveredLineIds = matchingIds(idToProps, props.layer_type, props.feature_id);
    for (const id of hoveredLineIds) {
        vectorGridLayer.setFeatureStyle(id, {
            weight: 4, opacity: 1, color: def.color, fill: false, interactive: true,
        });
    }
}
function unhighlightLineFeature() {
    if (vectorGridLayer) for (const id of hoveredLineIds) vectorGridLayer.resetFeatureStyle(id);
    hoveredLineIds = [];
}

function getLayerStyle(layerDef) {
    if (layerDef.type === "line") {
        return {
            weight: 2,
            color: layerDef.color,
            opacity: 0.9,
            fill: false,
            interactive: true,
        };
    }
    if (layerDef.type === "polygon") {
        return {
            weight: 1,
            color: layerDef.color,
            fillOpacity: 0,
            fill: true,
            opacity: 0.8,
            interactive: true,
        };
    }
    // Points: interactive: true is REQUIRED here — VectorGrid's PointSymbolizer
    // skips L.CircleMarker's constructor, so options.interactive is unset unless
    // we include it in the style. Without it, Canvas hit detection ignores points.
    return {
        radius: 5,
        weight: 2,
        color: layerDef.color,
        fillColor: layerDef.color,
        fillOpacity: 0.7,
        fill: true,
        interactive: true,
    };
}

function initMap() {
    map = L.map("map", {
        crs: L.CRS.Simple,
        minZoom: 0,
        maxZoom: 10,
        zoomControl: true,
        attributionControl: false,
    });

    // Custom scale bar in microns (Leaflet's built-in assumes meters)
    const scaleDiv = L.DomUtil.create("div", "micron-scale-bar");
    const scaleControl = L.control({ position: "bottomright" });
    scaleControl.onAdd = () => scaleDiv;
    scaleControl.addTo(map);

    map.on("zoomend", _updateZoomUI);  // keep the zoom readout + layer badges in sync as the user zooms
    // Re-baseline the loading pill at the start of every navigation gesture, so a zoom-out / pan
    // can't inflate the tile denominator with the previous view's still-in-flight tallies.
    map.on("zoomstart movestart", _resetLoading);

    map.on("zoomend moveend", () => {
        if (!metadata) return;
        const umPerPx = metadata.um_per_px;
        const rasterMaxZoom = _rasterOf(metadata).max_zoom;
        // Pixels per CSS pixel at current zoom
        const scale = Math.pow(2, rasterMaxZoom - map.getZoom());
        // Target ~100px bar width
        const barPx = 100;
        const barUm = barPx * scale * umPerPx;
        // Round to a nice number
        const nice = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
        const niceUm = nice.reduce((prev, n) => Math.abs(n - barUm) < Math.abs(prev - barUm) ? n : prev);
        const nicePx = Math.round(niceUm / (scale * umPerPx));
        scaleDiv.innerHTML =
            `<div style="width:${nicePx}px;border-bottom:2px solid #a0aec0;margin-bottom:2px;"></div>` +
            `<div style="text-align:center;font-size:0.75rem;color:#a0aec0;">${niceUm} µm</div>`;
    });

    map.setView([0, 0], 0);
}

initMap();
loadDatasets();

export { map, metadata, vectorGridLayer, hiddenLayers };
