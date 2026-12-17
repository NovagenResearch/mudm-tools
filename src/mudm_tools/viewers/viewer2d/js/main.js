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
// Range-read one name's (key -> value) from a LONG store (genes with counts, proteins with intensities, ...).
// The table is sorted by its name column, so only the row groups whose statistics include the name are read
// (all of them when a group has no statistics). The store says which columns to read; cached per dataset,
// store and name, since a gene and a protein can share a name.
async function _facetLongMap(datasetId, store, name){
  window._facetCache = window._facetCache || {};
  const ck = cacheKey(datasetId, store, name);
  if (window._facetCache[ck]) return window._facetCache[ck];
  const m = new Map();
  if (!store || !name) return m;
  const url = `${BASE_URL}/tiles2d/${datasetId}/${store.href}`;
  const file = await asyncBufferFromUrl({ url });
  const md = await parquetMetadataAsync(file);
  const span = rowSpan(md.row_groups, store.nameColumn, name);
  if (span){
    const rows = await parquetReadObjects({ file, metadata: md, columns: [store.key, store.nameColumn, store.valueColumn], rowStart: span[0], rowEnd: span[1] });
    for (const r of rows){ if (r[store.nameColumn] === name) m.set(String(r[store.key]), Number(r[store.valueColumn])); }
  }
  window._facetCache[ck] = m;
  return m;
}
// The names of a store whose list is not in the descriptor: the key column of its per-name table.
async function _facetStoreNames(datasetId, store){
  if (store.names) return store.names;
  if (!store.terms || !store.terms.href) return [];
  const file = await asyncBufferFromUrl({ url: `${BASE_URL}/tiles2d/${datasetId}/${store.terms.href}` });
  const col = store.terms.key || store.nameColumn;
  const rows = await parquetReadObjects({ file, columns: [col] });
  return rows.map(function(r){ return String(r[col]); });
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
// LONG facets (Xenium): the selected name's value, from the store that colours the cells (the gene store or a
// further one such as proteins), is dereferenced inline (quick readout — never hundreds of names). WIDE facets (CODEX/CosMx markers): the whole per-cell marker vector is shown from the prefetched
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
    const g = window._exprGene, st = window._exprStore;   // LONG: only the selected name's value (no dump)
    // Only from values loaded for this very selection: none while it loads, after a failed load or a switch.
    if (g && sameSelection(window._facetMapOf, currentDatasetId, st, g)){
      const v = window._facetMap.get(cid);
      if (st) out[hoverLabel(st, g)] = shownValue(v, st); else out[g + ' (facet)'] = (v == null ? 0 : v);
    }
  }
  if (window._facetDebug){ out['muDM (debug)'] = JSON.stringify(_muDMFeatureJSON(props)); }
  return out;
}
let _geneFilterOverlayHandler = null;   // the gene dropdown's overlay listener of the dataset now shown
// Numbers the overlay's loads, over all datasets: the values of a selection are shown only while its load is
// the latest one (see latestOnly in FacetStores.mjs).
const _exprLatest = latestOnly();
// Called by loadDataset before the view changes: the previous overlay left on the map would answer that change
// with tile requests for the previous dataset. The setup below still clears the handle, which stays until then.
function _dropExpressionOverlay(){
  _exprLatest.next();
  if (window._cellExprGrid) map.removeLayer(window._cellExprGrid);
}
function _setupCellExpressionLayer(datasetId, imageBounds, maxZoom){
  _exprLatest.next();   // a load of the previous dataset that is still in flight is dropped when it answers
  // The store dropdowns belong to one dataset: drop the previous dataset's before anything else, also when
  // this dataset has no facet store (the early return below), or they pile up in the panel on every switch.
  const _panelEl = document.getElementById('layer-panel');
  if (_panelEl) _panelEl.querySelectorAll('.facet-store-control').forEach(function(el){ el.remove(); });
  // The same goes for the previous dataset's listener on the gene dropdown and for the store it selected.
  const _gf = document.getElementById('gene-filter');
  if (_geneFilterOverlayHandler && _gf) _gf.removeEventListener('change', _geneFilterOverlayHandler);
  _geneFilterOverlayHandler = null;
  window._exprStore = null;
  // And the previous dataset's overlay: left on the map it goes on asking for that dataset's tiles, and a stack's
  // slice step (_init25DControls) must find no handle on it when this dataset gets no overlay.
  if (window._cellExprGrid) map.removeLayer(window._cellExprGrid);
  window._cellExprGrid = null;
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
  // LONG stores come from the descriptor: the gene store follows #gene-filter, and every further long store
  // (proteins today) gets a dropdown of its own below. window._exprStore is the store of window._exprGene.
  const _stores = (_store && !_isWide) ? longStores(facets) : [];
  const _geneStore = primaryStore(_stores);
  const _further = furtherStores(_stores);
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

  // Read the values of the selection (window._exprGene in window._exprStore) BEFORE (re)rendering, so the
  // overlay paints correct colours in a SINGLE pass: adding the layer and THEN redrawing tears every tile down
  // and reloads it (a blank frame). 'All genes' needs no read (the inline total_counts colours the cells).
  // The values are read into locals and become the shown ones only if this load is still the latest: a load
  // started later (another name, another dataset) wins, however late this one answers. The shown values keep
  // a record of the dataset, store and name they belong to (the hover row's check). Resolves to whether its
  // values are the shown ones.
  async function _loadSelection(){
    const number = _exprLatest.next();
    const name = window._exprGene, st = window._exprStore;
    let values = null, max = 1;
    if (name && _store){
      // Wide layout (markers): read one marker column (or project the prefetched whole store) and join by
      // cell_id. Long layout: range-read the selected store by its sorted name column.
      if (_isWide){
        values = await _facetWideMap(datasetId, facets, name);
        values.forEach(function(v){ if (v > max) max = v; });
      } else if (st){
        values = await _facetLongMap(datasetId, st, name);
        max = rampMax(values.values(), st);
      } else {
        values = new Map();
      }
    }
    if (!_exprLatest.isLatest(number)) return false;
    if (name && _store){ window._facetMap = values; window._facetMapOf = { datasetId, store: st, name }; window._geneMax = max; }
    else if (name){ window._geneMax = _geneMaxInline(name); }
    return true;
  }
  // The one way the overlay gets onto the map or takes a new selection, for the tick and for every dropdown
  // that colours the cells: read the selection, and if it is still the latest and the box is still ticked,
  // add the layer, or repaint it once when it is already there.
  let _cb = null;   // the Cell Expression tick box, made at the end of this function
  const _grid = window._cellExprGrid;
  async function _show(){
    // Nothing of an earlier dataset: its controls may still be used while loadDataset awaits, before this setup runs.
    if (datasetId !== currentDatasetId || !_cb || !_cb.checked) return;
    const shown = await _loadSelection();
    if (!shown || !_cb.checked || datasetId !== currentDatasetId) return;
    if (map.hasLayer(_grid)) _repaint(); else _grid.addTo(map);
  }
  // Reload the overlay's tiles so they take the new colours. Not Leaflet's redraw(): that takes the map zoom
  // unrounded and ignores the layer's zoom range, so at a fractional zoom (the first, fitted view) it asked
  // for tiles such as vectors/1.7/0/0.pbf and the overlay stayed empty until the next zoom. _resetView rounds
  // the zoom and keeps to the range, as every ordinary view change does.
  function _repaint(){
    _grid._removeAllTiles();
    _grid._resetView();
  }
  function _geneMaxInline(g){ let mx=1; if(!g) return mx;
    const vts=(window._cellExprGrid && window._cellExprGrid._vectorTiles)||{};
    for (const k in vts){ const fs=vts[k]._features||{}; for (const id in fs){ const p=fs[id].feature&&fs[id].feature.properties;
      if(p&&p.expression){ const v=_geneCountInline(p.expression,g); if(v>mx)mx=v; } } } return mx; }

  // LONG facets only: cell coloring follows the gene filter (a selected gene -> that gene's per-cell count,
  // range-read from the store; nothing selected -> the inline total_counts). For WIDE facets the #gene-filter
  // is the CELL-TYPE selector — it must NOT touch window._exprGene (a dedicated marker dropdown does that).
  // One listener only: the previous dataset's handler was removed at the top of this function.
  if (!_isWide && _gf){
    _geneFilterOverlayHandler = function(){
      const store = window._exprStore, name = window._exprGene;
      _useSource();   // no repaint while a further store colours the cells: the gene then only filters points
      if (window._exprStore !== store || window._exprGene !== name) _show();
    };
    _gf.addEventListener('change', _geneFilterOverlayHandler);
  }

  // FURTHER long stores: one dropdown each, the pattern of the wide stores' marker dropdown. A further store
  // colours the cells while its dropdown has a name selected; otherwise the gene dropdown does, as before. So
  // the transcripts of one gene can be shown over cells coloured by a protein.
  const _furtherSelects = [];
  if (_panelEl) _further.forEach(function(st){
    const div = document.createElement('div'); div.className = 'panel-divider facet-store-control'; _panelEl.appendChild(div);
    const title = document.createElement('div'); title.className = 'panel-title facet-store-control';
    title.textContent = st.label + ' (Cell Expression)'; _panelEl.appendChild(title);
    const sel = document.createElement('select'); sel.className = 'facet-store-filter facet-store-control';
    sel.dataset.store = st.name;
    sel.innerHTML = '<option value="">Select ' + st.label.toLowerCase() + '…</option>';
    _facetStoreNames(datasetId, st).then(function(names){
      names.slice().sort().forEach(function(n){ const o = document.createElement('option'); o.value = n; o.textContent = n; sel.appendChild(o); });
    }).catch(function(e){ console.warn('names of the ' + st.name + ' store could not be read', e); });
    sel.addEventListener('change', function(){
      if (sel.value) _furtherSelects.forEach(function(o){ if (o.sel !== sel) o.sel.value = ''; });
      _useSource(); _show();
    });
    _panelEl.appendChild(sel);
    _furtherSelects.push({ sel: sel, store: st });
  });

  // WIDE facets: a DEDICATED marker dropdown (NOT the cell-type #gene-filter) drives the expression overlay.
  // Populated from the wide store's field names (== markers); on change the chosen marker becomes the active
  // _exprGene and the existing recolor runs (reusing _facetWideMap/_facetPrefetchAll). The whole wide store is
  // also prefetched eagerly so the per-cell marker HOVER (_withFacetMarkers) finds window._facetWide populated.
  let _mf = null;
  if (_isWide){
    const _names = Object.keys(facets.fields || {}).slice().sort();
    const _panel = document.getElementById('layer-panel');
    if (_names.length && _panel){
      const _div = document.createElement('div'); _div.className = 'panel-divider facet-store-control'; _panel.appendChild(_div);
      const _t = document.createElement('div'); _t.className = 'panel-title facet-store-control'; _t.textContent = 'Marker (Cell Expression)';
      _panel.appendChild(_t);
      _mf = document.createElement('select'); _mf.id = 'marker-filter'; _mf.className = 'facet-store-control';
      _mf.innerHTML = '<option value="">Select marker…</option>';
      _names.forEach(function(n){ const o = document.createElement('option'); o.value = n; o.textContent = n; _mf.appendChild(o); });
      const _markerFilterChange = function(){ _useSource(); _show(); };
      _mf.addEventListener('change', _markerFilterChange);
      _panel.appendChild(_mf);
    }
    if (facets.prefetch) _facetPrefetchAll(datasetId, facets);  // eager: hover is synchronous, store must be ready
  }
  // What colours the cells now: WIDE: the marker dropdown; LONG: a further store's dropdown with a selection,
  // else the gene dropdown on the gene store (without a gene store it selects nothing here).
  function _useSource(){
    if (_isWide){ window._exprStore = null; window._exprGene = (_mf && _mf.value) || ''; return; }
    const chosen = _furtherSelects.find(function(o){ return o.sel.value; });
    if (chosen){ window._exprStore = chosen.store; window._exprGene = chosen.sel.value; return; }
    window._exprStore = _geneStore;
    window._exprGene = ((_store && !_geneStore) ? '' : (_gf && _gf.value)) || '';
  }

  const _tc = document.getElementById('layer-toggles');
  if (!_tc) return;
  const _w = document.createElement('label'); _w.className = 'layer-toggle';
  _cb = document.createElement('input'); _cb.type = 'checkbox'; _cb.checked = false;
  _cb.addEventListener('change', function(){
    if (_cb.checked) {
      _useSource();                                      // WIDE: the marker dropdown; LONG: see _useSource
      _show();
    } else {
      map.removeLayer(_grid);                            // a load still in flight keeps its values; _show adds nothing
    }
  });
  const _sw = document.createElement('span'); _sw.className = 'layer-swatch'; _sw.style.background = 'linear-gradient(90deg,#00007f,#0000ff,#00ffff,#00ff00,#ffff00,#ff0000,#7f0000)';
  _w.appendChild(_cb); _w.appendChild(_sw); _w.appendChild(document.createTextNode('Cell Expression'));
  _tc.appendChild(_w);
}
// Sizes and zooms come from the carrier drawn (`carrier`, by default the one on show): its single tile raster,
// else its default channel. A dataset without a raster is sized by its bounds and vector layers.
function _rasterOf(m, carrier = _carrier){
  if (carrier !== 'store' && m && m.raster) return m.raster;
  const sizeFromBounds = frameSizeFromBounds(m && m.bounds_um, m && m.um_per_px);
  let mz = 0; (((m && m.vectors && m.vectors.layers) || [])).forEach(function(l){ mz = Math.max(mz, l.max_zoom||0); });
  // A z-stack or multichannel dataset carries `rasters` (no singular `raster`), a store its `store_rasters`: the
  // default asset (else the first) gives the native max zoom, size and tile size, so a raster-only stack is
  // not sized by its vectors.
  const rs = channelsOf(m, carrier);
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
import { closeColorPicker, toggleColorPicker } from "./ColorPicker.js";
import { InfoPanel } from "./InfoPanel.js";
import { PropertiesPanel } from "./PropertiesPanel.js";
import { matchingIds } from "./FeatureGroup.js";
import { activeCarrier, channelsOf, dataMaxZoom, frameSizeFromBounds, loadDescriptor } from "./descriptor.js";
import { ChunkCache, openStore } from "./ZarrStore.js";
import { createZarrChannelLayer } from "./ZarrChannelLayer.js";
import { displayWindow, windowRange } from "./ZarrImage.js";
import { decompress } from "./vendor/fzstd.mjs";
import { TileLoadCounter } from "./TileLoadCounter.mjs";
import { SelectValueCache } from "./SelectValueCache.mjs";
import { POINT_RADIUS, pointRadius, pointSize, startsHidden } from "./PointDensity.mjs";
import { longStores, primaryStore, furtherStores, cacheKey, rampMax, shownValue, hoverLabel, rowSpan, latestOnly, sameSelection } from "./FacetStores.mjs";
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
// --- Channels: every checked channel is its own layer (tiles, or an OME-Zarr store's canvases) in its own pane,
// tinted by an SVG colour matrix and screen-blended over the others, so several channels read as one additive
// overlay.
const _TINTS = ['#ffffff', '#00ffff', '#ff00ff', '#ffff00', '#00ff00', '#ff0000', '#0000ff'];  // white, then the palette
let _carrier = null;        // the carrier on show: 'tiles' (tile pyramids), 'store' (an OME-Zarr store) or null
// `?raster=tiles` or `?raster=store`: the carrier every dataset of the page load opens on when it lists it.
const _rasterAsked = new URLSearchParams(location.search).get('raster');
let _stack = null;          // { id, m } of the dataset whose channels are on show; null for a single image
let _chans = [];            // per channel of the carrier on show: { on, color '#rrggbb', opacity 0-100, layer,
                            //   asset (its descriptor entry), store (the opened store, store carrier only),
                            //   window ([lo, hi] in stored units, store carrier only) }
let _rasterOpts = null;     // loadDataset's raster layer options; every channel layer starts from them
let _rasterHidden = false;  // the layer panel's raster toggle, for the channel panes
const _MAX_STORE_CHANNELS = 6;  // store channels on at once: the palette's six colours beyond white
function _isStack(m) { return !!(m && m.depth && m.rasters); }
// Channels mode: a layer and a row per channel, for a stack, for more than one channel in the carrier on show,
// and for the store carrier whatever its channel count. A single tile image stays one plain layer.
function _usesChannels(m) {
    if (_carrier === 'store') return true;
    return _carrier === 'tiles' && (_isStack(m) || channelsOf(m, 'tiles').length > 1);
}
// A colour of the descriptor or of the store ('rrggbb', '#' optional) as '#rrggbb'; null when it is none.
function _hexColor(v) {
    const m = /^#?([0-9a-f]{6})$/i.exec(typeof v === 'string' ? v.trim() : '');
    return m ? '#' + m[1].toLowerCase() : null;
}
// OME-Zarr stores: opened once per URL for the session; their decoded chunks share one cache on the page.
function _rasterCacheMiB() {
    const mib = Number(new URLSearchParams(location.search).get('rasterCache'));   // ?rasterCache=<MiB>
    return Number.isFinite(mib) && mib > 0 ? mib : 256;
}
const _chunkCache = new ChunkCache(_rasterCacheMiB() * 1024 * 1024);
const _stores = new Map();  // store URL -> Promise of the opened store; an opening that fails is forgotten
// A store asset's `href` is relative to the dataset's folder, or a server path starting with '/'.
function _storeUrl(id, href) {
    return href.charAt(0) === '/' ? BASE_URL + href : `${BASE_URL}/tiles2d/${id}/${href}`;
}
function _storeFor(href) {
    const url = _storeUrl(currentDatasetId, href);
    let opened = _stores.get(url);
    if (!opened) {
        const m = metadata;
        const asset = channelsOf(m, 'store').find(function (r) { return r.href === href; });
        const slices = m.depth && m.depth.slice_count != null ? m.depth.slice_count : null;
        opened = openStore(url, asset, slices, {
            fetch: function (u, init) { return fetch(u, init); }, zstd: decompress, cache: _chunkCache,
            log: function (line) { console.warn('OME-Zarr store ' + url + ': ' + line); },
        });
        _stores.set(url, opened);
        opened.catch(function () { if (_stores.get(url) === opened) _stores.delete(url); });
    }
    return opened;
}
// A store channel's tile with a chunk that could not be read is painted with the fill value, and Leaflet fires
// `tileerror` with the error (an aborted tile never gets there). Said once per store and raster build, in the
// console and under the image toggle; the tile stays as painted and the carrier stays.
const _chunkFailures = new Set();  // the store hrefs said so in the build on show; _buildRaster empties it
function _sayChunkFailures(layer, href) {
    const datasetId = currentDatasetId, build = _rasterBuilds;
    layer.on('tileerror', function (e) {
        if (build !== _rasterBuilds || _chunkFailures.has(href)) return;
        _chunkFailures.add(href);
        const first = (e.error && e.error.message) || String(e.error);
        console.warn(`Dataset ${datasetId}: the OME-Zarr store ${href}: some chunks could not be read and are drawn as the fill value (first: ${first})`);
        LayerPanel.rasterNote(`The OME-Zarr store ${href}: some chunks could not be read and are drawn as the fill value (first: ${first})`);
    });
}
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
    const hex = _chans[i].color;
    const rgb = [1, 3, 5].map(function (k) { return parseInt(hex.substr(k, 2), 16) / 255; });
    const f = document.getElementById('tint-' + i);
    // Grey in, colour out: the input's red (its grey value) scaled by the colour's r, g and b; alpha kept.
    if (f) f.firstChild.setAttribute('values', rgb[0] + ' 0 0 0 0  ' + rgb[1] + ' 0 0 0 0  ' + rgb[2] + ' 0 0 0 0  0 0 0 1 0');
    // White leaves grey as it is, so it gets no filter: a lone default channel renders exactly as before.
    map.getPane(_chPaneName(i)).style.filter = hex === '#ffffff' ? '' : 'url(#tint-' + i + ')';
}
// A channel layer's identity, which the slice step compares: a tile channel's URL template, or for a store
// channel `<store>#c<channel>z<slice>`, the `_mudmUrl` ZarrChannelLayer gives its layers.
function _chUrl(i, z) {
    if (_carrier === 'store') {
        const c = _chans[i];
        return c.store.url + '#c' + c.asset.channel_index + 'z' + _chSlice(c, z);
    }
    return _rasterUrl(_stack.id, _stack.m, i, z);
}
// The slice a store channel draws: the one on show (or `z`), 0 for a store without a slice axis.
function _chSlice(c, z) {
    if (c.store.table.sliceAxis === null) return 0;
    return z != null ? z : (window.__curZ || 0);
}
function _chNew(i) {
    const c = _chans[i];
    const opts = L.extend({}, _rasterOpts, { pane: _chPaneName(i), opacity: c.opacity / 100, className: 'ch-layer' });
    let l;
    if (_carrier === 'store') {
        l = createZarrChannelLayer(c.store, {
            channel: c.asset.channel_index, slice: _chSlice(c), options: opts, window: c.window,
        });
        _sayChunkFailures(l, c.asset.href);
    } else {
        l = _rasterLayerFor(_chUrl(i), opts);
    }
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
    if (_carrier === 'store') return;  // a store's neighbouring slices are not fetched ahead (three times the bytes)
    const want = [];
    const on = _chans.map(function (c, i) { return c.on ? i : -1; }).filter(function (i) { return i >= 0; });
    if (_stack && _stack.m.depth && on.length && on.length <= _PREFETCH_MAX_CHANNELS) {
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
// stay, emptied and with their styles cleared; the tint <svg> goes, and so does the control with the channel
// rows (also while the next dataset's store is still opening).
function _dropStack() {
    closeColorPicker();   // its swatch goes with the rows
    _dropPending();
    _dropPrefetch();
    _chans.forEach(function (c) { if (c.layer) map.removeLayer(c.layer); });
    _chans = []; _stack = null; _rasterHidden = false;
    if (_zCtrl) { map.removeControl(_zCtrl); _zCtrl = null; }
    for (let i = 0, p; (p = map.getPane(_chPaneName(i))); i++) {
        p.style.filter = ''; p.style.mixBlendMode = ''; p.style.display = '';
    }
    const svg = document.getElementById('channel-tints');
    if (svg) svg.remove();
}
// LayerPanel keeps the object it is given and calls setOpacity(0 or 1) on it. A single image has one raster
// layer; with channels the toggle hides or shows every channel pane, and each channel keeps its own opacity.
const _rasterHandle = {
    setOpacity(o) {
        if (rasterLayer) rasterLayer.setOpacity(o);
        _rasterHidden = !o;
        _chans.forEach(function (c, i) { const p = map.getPane(_chPaneName(i)); if (p) p.style.display = _rasterHidden ? 'none' : ''; });
    },
};
let _zCtrl = null;   // the current dataset's Z/channel control (one at a time; replaced on every switch)
// Point a vector grid at a new address. Leaflet's setUrl redraws at the map's unrounded zoom and ignores the
// layer's zoom range (a fractional first view then asked for tiles such as vectors/z001/2.85/0/0.pbf), so set
// the address alone and rebuild the tiles by _resetView, which rounds the zoom and keeps to the range.
function _setVectorUrl(layer, url) {
    layer.setUrl(url, true);
    if (layer._map) { layer._removeAllTiles(); layer._resetView(); }
}
// A stack opens framed at an integer zoom on its middle slice. Set once per dataset, before its raster is
// built: a carrier switch rebuilds the raster and keeps both.
function _initStackView(m, map, id) {
    if (!m.depth || !_usesChannels(m)) return;  // no-op for normal single-plane 2D datasets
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
    // setupVectorLayer built the grid before the mid-stack slice was chosen; it shows nothing yet, so
    // pointing it at the slice costs no flicker here. The channel layers are created at that slice directly.
    if (vectorGridLayer && vectorGridLayer.setUrl) _setVectorUrl(vectorGridLayer, _vectorTemplate(_vectorUrl(id, m)));
}
// The channels that open. A store: its `is_default` channels, at most six, else its first. Tiles: the default
// channel, else the first; a stack keeps its rule, the nuclear 405 channel when present, else the first.
function _startChannels(m, rs) {
    if (_carrier === 'store') {
        const dflt = rs.map(function (r, i) { return r.is_default ? i : -1; }).filter(function (i) { return i >= 0; });
        return dflt.length ? dflt.slice(0, _MAX_STORE_CHANNELS) : [0];
    }
    if (_isStack(m)) {
        const nuc = rs.findIndex(function (r) { return String(r.id) === '405'; });
        return [nuc >= 0 ? nuc : 0];
    }
    const d = rs.findIndex(function (r) { return r.is_default; });
    return [d >= 0 ? d : 0];
}
// The channel rows and their layers, for a dataset in channels mode (_usesChannels): every channel of the
// carrier on show gets a layer in its own pane, tinted and screen-blended; `stores` holds the opened stores by
// href for the store carrier. The slice slider comes only with a slice axis.
function _init25DControls(m, map, id, stores) {
    window._map = map;                          // debug / Playwright hook (all datasets)
    // Drop the previous dataset's control first, also when the new dataset is not a stack: otherwise a
    // second slider appears, and listeners looked up by id attach to the first one. Removing the control
    // removes its elements and their listeners, so the old closure can no longer drive the current layers.
    if (_zCtrl) { map.removeControl(_zCtrl); _zCtrl = null; }
    if (!_usesChannels(m)) return;              // one image, or none: no channel rows
    var rs = channelsOf(m, _carrier);
    var starts = _startChannels(m, rs), rank = 0;
    // Colours: the asset's, else the store's omero colour, else white for the first channel that opens (so a
    // stack opens as it did with one grey channel) and the palette in order for the others.
    _stack = { id: id, m: m };
    _chans = rs.map(function (r, i) {
        var store = _carrier === 'store' ? stores.get(r.href) : null;
        var omero = store && store.omero ? store.omero[r.channel_index] : null;
        var color = _hexColor(r.color) || _hexColor(omero && omero.color);
        if (!color) color = i === starts[0] ? _TINTS[0] : _TINTS[1 + (rank++ % (_TINTS.length - 1))];
        return { on: starts.indexOf(i) >= 0, color: color, opacity: 100, layer: null, asset: r, store: store,
                 window: store ? displayWindow({ 'mudm:window': r.window }, omero, store.table.dtype) : null };
    });
    _injectTints(_chans.length);
    _chans.forEach(function (c, i) { _chPane(i); _applyTint(i); });
    var refresh = function () {
        // Belt and braces: the control (and so these listeners) is removed on a switch, but a stale call
        // must still never point the current layers at this dataset's tiles.
        if (id !== currentDatasetId) return;
        _swapStack();
        if (vectorGridLayer && vectorGridLayer.setUrl) _setVectorUrl(vectorGridLayer, _vectorTemplate(_vectorUrl(id, m)));
        if (window._cellExprGrid && window._cellExprGrid.setUrl) _setVectorUrl(window._cellExprGrid, _vectorTemplate(_vectorUrl(id, m)));
    };
    var ctrl = L.control({ position: 'topleft' });   // topleft (under zoom); bottomleft is the InfoPanel
    ctrl.onAdd = function () {
        var d = L.DomUtil.create('div', 'zslice-ctrl');
        d.style.cssText = 'background:rgba(0,0,0,0.65);color:#fff;padding:6px 8px;border-radius:4px;font:12px sans-serif;';
        if (m.depth) {   // the slice slider: only with a slice axis
            d.innerHTML = 'Z <input id="z-sl" type="range" min="0" max="' + ((m.depth.slice_count || 1) - 1) +
                '" value="' + window.__curZ + '" style="vertical-align:middle"> <span id="z-lab">' + window.__curZ + '</span>';
        }
        var limit = L.DomUtil.create('div', 'ch-limit', d);   // says why a seventh store channel was refused
        limit.hidden = true;
        var rows = L.DomUtil.create('div', 'ch-rows', d);     // scrolls beyond twelve rows (style.css)
        _chans.forEach(function (c, i) { _chWin(i, rows.appendChild(_chRow(rs[i], i))); });
        L.DomEvent.disableClickPropagation(d);
        L.DomEvent.disableScrollPropagation(rows);            // the wheel scrolls the rows, not the map
        // Bind to this control's own elements, not document.getElementById: the ids are the same for every
        // dataset, and a lookup by id would find whichever control came first.
        if (m.depth) {
            d.querySelector('#z-sl').addEventListener('input', function (e) {
                window.__curZ = +e.target.value; d.querySelector('#z-lab').textContent = e.target.value; refresh();
            });
        }
        return d;
    };
    ctrl.addTo(map);
    _zCtrl = ctrl;
    starts.forEach(function (i) { _chShow(i); });
}
// A refused seventh store channel: the control says why for three seconds.
let _chLimitTimer = null;
function _chLimit(row) {
    var box = row.closest('.zslice-ctrl');
    var limit = box && box.querySelector('.ch-limit');
    if (!limit) return;
    limit.textContent = 'At most six channels at once.';
    limit.hidden = false;
    clearTimeout(_chLimitTimer);
    _chLimitTimer = setTimeout(function () { limit.hidden = true; }, 3000);
}
// Cursor readout (bottom right): column and row at full resolution, millimetres, with the store carrier the stored
// value of each channel that is on and, for a stack, the slice. Display only. One at a time; the handler goes with
// the control so it never reads another dataset's scale.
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
        // From memory only, at the level on show (`~`: a coarser level's mean); a chunk not in memory is left out.
        if (_carrier === 'store') _chans.forEach(function (c, i) {
            var v = c.on && c.layer ? c.layer.valueAt(p.x, p.y, map.getZoom()) : null;
            if (v) t += ' \u00b7 ' + (c.asset.name != null ? c.asset.name : i) + ' ' + (v.exact ? '' : '~') +
                _storedText(v.value, c.store.table.dtype);
        });
        if (stack) t += ' \u00b7 slice ' + window.__curZ;
        box.textContent = t;
    };
    map.on('mousemove', _readoutHandler);
}
// A stored value as shown: an integer as it is, a float with four significant digits.
function _storedText(v, dtype) { return dtype === 'float32' ? v.toPrecision(4) : String(v); }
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
    sw.title = 'Click to choose the colour';
    sw.style.cssText = 'display:inline-block;width:12px;height:12px;border-radius:2px;cursor:pointer;' +
        'border:1px solid rgba(255,255,255,0.6);background:' + c.color;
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
    on.addEventListener('change', function () {
        if (!live()) return;
        // At most six store channels on at once: a seventh springs back, and the control says why.
        if (on.checked && _carrier === 'store' &&
            _chans.filter(function (o) { return o.on; }).length >= _MAX_STORE_CHANNELS) {
            on.checked = false;
            _chLimit(row);
            return;
        }
        if (on.checked) _chShow(i); else _chHide(i);
        _chWin(i, row);
    });
    sw.addEventListener('click', function () {   // the colours to choose from: the palette, or any other
        if (!live()) return;
        toggleColorPicker(sw, _TINTS, c.color, function (color) {
            if (!live()) return;
            c.color = color; sw.style.background = color; _applyTint(i);
        });
    });
    op.addEventListener('input', function () { if (live()) _chOpacity(i, +op.value); });
    return row;
}
// The window row under a store channel that is on: two sliders over the store's range, the window's two ends, and
// `auto`, back to the starting window. A drag repaints the tiles on show from the chunks they hold. Rebuilt or
// removed at every check and uncheck, from the channel's window; a tile channel has none.
function _chWin(i, row) {
    var c = _chans[i], old = row.nextElementSibling;
    if (old && old.classList.contains('ch-window')) old.remove();
    if (_carrier !== 'store' || !c.on) return;
    var dtype = c.store.table.dtype, omero = (c.store.omero || [])[c.asset.channel_index];
    var start = displayWindow({ 'mudm:window': c.asset.window }, omero, dtype), r = windowRange(omero, dtype);
    var range = [Math.min(r[0], start[0]), Math.max(r[1], start[1])];  // a foreign store's window may lie outside
    var step = dtype === 'float32' ? (range[1] - range[0]) / 1000 || 1 : 1;
    var win = L.DomUtil.create('div', 'ch-window');
    row.after(win);
    var lo = L.DomUtil.create('input', 'ch-win', win), hi = L.DomUtil.create('input', 'ch-win', win);
    var shown = L.DomUtil.create('span', 'ch-win-val', win);
    var auto = L.DomUtil.create('button', 'ch-auto', win);
    auto.type = 'button'; auto.textContent = 'auto'; auto.title = 'Back to the starting window';
    var show = function (w) {
        lo.value = String(w[0]); hi.value = String(w[1]);
        shown.textContent = _windowText(w[0], dtype) + ' \u2013 ' + _windowText(w[1], dtype);
    };
    var set = function (w) {
        if (_chans[i] !== c) return;  // a removed control's row must not drive a later stack
        c.window = w; show(w);
        [c.layer, _pending && _pending.layers.get(i)].forEach(function (l) { if (l) l.setWindow(w); });
    };
    [lo, hi].forEach(function (s, k) {
        s.type = 'range'; s.min = String(range[0]); s.max = String(range[1]); s.step = String(step);
        s.title = k ? 'Window high' : 'Window low';
        s.addEventListener('input', function () { set(_windowKept(+lo.value, +hi.value, k, range, step)); });
    });
    auto.addEventListener('click', function () { set(start); });
    show(c.window);
}
// A window end as shown (the window applied keeps its exact value): for an integer type rounded to the nearest
// integer, since a measured window need not be whole; a float with four significant digits.
function _windowText(v, dtype) { return dtype === 'float32' ? v.toPrecision(4) : String(Math.round(v)); }
// The window after one slider moved (`moved`: 0 the low end, 1 the high end): the moved end stops a step short of
// the other, and pushes it where the range leaves no room, so `lo` stays at least a step below `hi`.
function _windowKept(lo, hi, moved, range, step) {
    if (hi - lo >= step) return [lo, hi];
    if (moved === 0) { lo = Math.max(range[0], hi - step); return [lo, Math.max(hi, lo + step)]; }
    hi = Math.min(range[1], lo + step);
    return [Math.min(lo, hi - step), hi];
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

// The radius of every point layer's points, set by the layer panel's slider (PointDensity.mjs). Kept for the
// page, so it survives a dataset switch.
let _pointRadius = POINT_RADIUS.initial;
function _pointSize(weight) { return pointSize(_pointRadius, weight); }

// A restyled point is cleared only inside its new outline, so a jump to a much smaller size would leave a rim of
// the old circles. Dropping a tile's partial repaint area makes its pending repaint clear and draw the whole tile.
function _repaintTilesWhole() {
    const tiles = vectorGridLayer && vectorGridLayer._vectorTiles;
    if (!tiles) return;
    for (const key in tiles) {
        if (tiles[key] && tiles[key]._redrawRequest) tiles[key]._redrawBounds = null;
    }
}

async function loadDataset(datasetId) {
    if (datasetId === currentDatasetId) return;  // ignore duplicate re-selects (deep-link shim's 'change')
    currentDatasetId = datasetId;
    const load = ++datasetLoad;
    PropertiesPanel.clear();  // hidden and emptied on every switch, before the next descriptor is awaited
    InfoPanel.unpin();  // a feature pinned or hovered on the previous dataset goes with it
    _resetLoading();  // new dataset → drop any stale in-flight tallies
    // Consume the muDM TileModel (tilejson.json); metadata.json is a transition fallback. `vm.meta` is
    // the metadata-shaped view the raster/2.5D/facet machinery reads — one descriptor, one fetch.
    const vm = await loadDescriptor(BASE_URL, datasetId);
    // The user switched datasets while this descriptor loaded (A -> B, or A -> B -> A): drop it, so the panel and
    // the layers never show a dataset that is no longer selected; the latest load does the work.
    if (load !== datasetLoad) return;
    metadata = vm.meta;
    _carrier = activeCarrier(metadata, _rasterAsked);  // `?raster=` if listed, else the first listed, or none
    if (metadata.properties) PropertiesPanel.show(metadata.properties);

    if (rasterLayer) { map.removeLayer(rasterLayer); rasterLayer = null; }
    _dropStack();  // the previous stack's channel layers, loading or fading out included, must not stay
    InfoPanel.unpin();  // a feature pinned or hovered while this descriptor loaded goes with the previous layers
    if (vectorGridLayer) { map.removeLayer(vectorGridLayer); }
    _dropExpressionOverlay();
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

    // A very dense point layer starts unticked (PointDensity.mjs): the style rule and the layer panel
    // both read this set, so it is filled before the grid and the panel are made.
    for (const layerDef of ((metadata.vectors && metadata.vectors.layers) || [])) {
        if (startsHidden(layerDef, { image_size_px: [imgW, imgH], max_zoom: rasterMaxZoom })) {
            hiddenLayers.add(layerDef.id);
        }
    }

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
    // The raster layers themselves come from _buildRaster, once the view, the vector layers and (for a stack)
    // the zoom and the slice are set.

    _firstView(dataBounds, mapMaxZoom);

    if (rasterOnly) {
        vectorGridLayer = null;  // no vector tiles to fetch; LayerPanel hides the feature filter without a grid
    } else {
        setupVectorLayer(datasetId, imageBounds, vectorMaxZoom);
    }
    LayerPanel.init(metadata, _carrier ? _rasterHandle : null, vectorGridLayer, hiddenLayers, datasetId, {
        min: POINT_RADIUS.min, max: POINT_RADIUS.max, step: POINT_RADIUS.step, value: _pointRadius,
        // Loaded tiles are restyled in place: no tile is requested again.
        onChange(value) {
            _pointRadius = pointRadius(value);
            if (vectorGridLayer && vectorGridLayer.restyleAll) {
                vectorGridLayer.restyleAll();
                _repaintTilesWhole();
            }
            return _pointRadius;
        },
    });
    // Two carriers listed: the `Pixels:` switch. A click on the panel of an earlier load does nothing.
    LayerPanel.carrierSwitch(metadata.raster_carriers, _carrier, function (kind) {
        if (load === datasetLoad) _setCarrier(kind);
    });
    _initStackView(metadata, map, datasetId);
    _buildRaster(datasetId);  // at once for tiles; a store is opened first, and the rest does not wait for it
    _setupReadout(metadata, map, rasterMaxZoom, umPerPx);
    _setupCellExpressionLayer(datasetId, imageBounds, vectorMaxZoom);  // facet-store join overlay + toggle
    _updateZoomUI();  // initialize the zoom readout + per-layer badges for the freshly-built panel
}

// The raster of the carrier on show: one plain layer for a single tile image, else the channel rows and a
// layer per channel that is on. A store is opened first (once per page); one that cannot be drawn is said so
// in the console and the layer panel, and gives way to the tiles when the dataset lists them, else the dataset
// shows no image. The view, the slice and the vector layers are not touched: a carrier switch calls this again.
// It is started without `await`, so nothing may escape it: anything else that throws is one console line.
let _rasterBuilds = 0;  // numbers the builds: a store that opens after a later build or dataset load is dropped
async function _buildRaster(datasetId) {
    const load = datasetLoad, build = ++_rasterBuilds, m = metadata;
    _chunkFailures.clear();  // the chunks that fail in this build are said again
    try {
        let stores = null;
        if (_carrier === 'store') {
            const hrefs = Array.from(new Set(channelsOf(m, 'store').map(function (r) { return r.href; })));
            // A promise per store, so a throw while opening one (an asset without `href`) fails that store only.
            const opened = await Promise.allSettled(hrefs.map(function (href) {
                return new Promise(function (resolve) { resolve(_storeFor(href)); });
            }));
            if (load !== datasetLoad || build !== _rasterBuilds) return;
            stores = new Map();
            opened.forEach(function (o, k) {
                if (o.status === 'fulfilled') { stores.set(hrefs[k], o.value); return; }
                const message = (o.reason && o.reason.message) || String(o.reason);
                console.warn(`Dataset ${datasetId}: the OME-Zarr store ${hrefs[k]} cannot be drawn: ${message}`);
                LayerPanel.rasterNote(`The OME-Zarr store ${hrefs[k]} cannot be drawn: ${message}`);
            });
            if (stores.size < hrefs.length) {
                stores = null;
                _carrier = activeCarrier(m, 'tiles') === 'tiles' ? 'tiles' : null;
                LayerPanel.markCarrier(_carrier);  // the switch, if any, shows the carrier drawn
            }
        }
        if (_carrier) {
            // The raster options follow the carrier drawn: its default channel's size, native zoom and tile size.
            const r = _rasterOf(m, _carrier);
            _rasterOpts = L.extend({}, _rasterOpts, {
                maxNativeZoom: r.max_zoom, tileSize: r.tile_size || 256,
                bounds: L.latLngBounds(map.unproject([0, r.image_size_px[1]], r.max_zoom),
                                       map.unproject([r.image_size_px[0], 0], r.max_zoom)),
            });
        }
        _init25DControls(m, map, datasetId, stores);  // the channel rows and their layers, in channels mode
        if (!_usesChannels(m) && _carrier === 'tiles') {
            // A single tile image: one plain layer, kept under the vector layers that are already on the map, and
            // hidden when a carrier switch finds the image toggle off.
            rasterLayer = _rasterLayerFor(_rasterUrl(datasetId, m),
                                          L.extend({}, _rasterOpts, { zIndex: 0, opacity: _rasterHidden ? 0 : 1 }));
            _wireTileCounting(rasterLayer);
            rasterLayer.addTo(map);
        }
    } catch (e) {
        if (load !== datasetLoad || build !== _rasterBuilds) return;  // a later build or dataset owns the view
        console.error(`Dataset ${datasetId}: the image could not be built:`, e);
    }
}
// The layer panel's `Pixels:` switch: the raster of the other carrier, built in place. The view, the slice, the
// vector layers, the facet overlay and the layer toggles stay; the channel rows and windows start afresh.
function _setCarrier(kind) {
    if (!metadata || kind === _carrier || activeCarrier(metadata, kind) !== kind) return;
    const gone = _chans.map(function (c) { return c.layer; }).concat([rasterLayer]).filter(Boolean);
    const hidden = _rasterHidden;
    _dropStack();  // the channel layers and rows, and the slice step in flight
    if (rasterLayer) { map.removeLayer(rasterLayer); rasterLayer = null; }
    gone.forEach(_releaseLoading);  // removed mid-load they never fire `load`: the loading pill must not wait for them
    _rasterHidden = hidden;  // the image toggle keeps its state
    _carrier = kind;
    LayerPanel.markCarrier(kind);
    _buildRaster(currentDatasetId);  // started as loadDataset starts it
}

// Reflect the current tile zoom in the layer panel: a "Zoom z / max" readout plus per-layer presence
// badges that grey out when the current zoom is below a layer's min_zoom (i.e. it isn't rendered yet).
// DOM-driven (reads elements LayerPanel builds), so a single persistent zoomend handler covers every
// dataset. `Math.round(map.getZoom())` is the tile z VectorGrid actually requests (== `coords.z`), so
// the badge active-state matches the display gate exactly.
function _updateZoomUI() {
    if (!map || !metadata) return;
    const z = Math.round(map.getZoom());
    // The deepest zoom of the data: the raster drawn (if any) or a real vector layer, whichever goes deeper.
    const zmax = dataMaxZoom(_carrier ? _rasterOf(metadata).max_zoom : null, _realLayers(metadata));
    const readout = document.getElementById("zoom-readout");
    if (readout) readout.textContent = `Zoom ${z} / ${zmax}`;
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
                return Object.assign({
                    color: color, fillColor: color,
                    fillOpacity: 0.7, fill: true,
                    interactive: true,
                }, _pointSize(1));
            }
            if (geneColorMap) {
                const _muDMcat = properties.cell_type || properties.cluster || properties.class || properties.category || properties.gene_name;
                if (_muDMcat && geneColorMap[_muDMcat]) {
                    if (window._hiddenGeneCategories && window._hiddenGeneCategories.has(_muDMcat)) {
                        return { opacity: 0, fillOpacity: 0, radius: 0, weight: 0 };
                    }
                    const _c = geneColorMap[_muDMcat];
                    // The radius matters to points only; a polygon keeps its 1 px outline.
                    return Object.assign({ color: _c, fillColor: _c, fillOpacity: 0.45, fill: true, interactive: true }, _pointSize(1));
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
    return Object.assign({
        color: layerDef.color,
        fillColor: layerDef.color,
        fillOpacity: 0.7,
        fill: true,
        interactive: true,
    }, _pointSize(2));
}

// The first view of a dataset, set in one step: the data fitted and centred, zoom-out floored at the fit
// (muDM-min-zoom: it cannot reveal the empty margin of the square tile world), panning bound to the data and
// a margin, and the zoom capped at the available tiles, plus over-zoom when raster-only (muDM-cap-maxzoom).
// The order matters. The previous dataset's bounds and lowest zoom go first: a fit computed under them is
// clamped to the old floor. Nothing animates: a call that runs while an animation is under way ends on the
// animation's target, and the tiles are then placed for one view and the map shows another. zoomSnap is off
// throughout, so the fit keeps its fraction in the view as well, and is restored for the user's zooming (left
// off, integer zoom steps are lost and the canvas expression overlay flickers).
// Not map.stop(): from a fractional zoom (the fitted view) it snaps the zoom with an animation of its own.
let _firstViews = 0;  // numbers the calls: a view waiting for a zoom animation gives way to a later one
function _firstView(dataBounds, mapMaxZoom) {
    const call = ++_firstViews;
    map.setMaxBounds(null);
    map.setMinZoom(0);
    // Into the new zoom range without animation first: setMaxZoom zooms a map that is above it, animated.
    if (map.getZoom() > mapMaxZoom) map.setView(map.getCenter(), mapMaxZoom, { animate: false });
    map.setMaxZoom(mapMaxZoom);
    const snap = map.options.zoomSnap;
    map.options.zoomSnap = 0;
    try {
        const fit = map.getBoundsZoom(dataBounds);
        if (isFinite(fit)) {
            map.setView(dataBounds.getCenter(), fit, { animate: false });
            if (map.getZoom() !== fit) {
                // A zoom animation was under way (the user's wheel, a double click) and the map ignores a new
                // view until it ends: set this one then.
                map.once("zoomend", function () { if (call === _firstViews) _firstView(dataBounds, mapMaxZoom); });
                return;
            }
            map.setMinZoom(fit);
        } else {
            map.fitBounds(dataBounds, { animate: false });
        }
        map.panInsideBounds(dataBounds.pad(0.2), { animate: false });
        map.setMaxBounds(dataBounds.pad(0.2));
    } finally {
        map.options.zoomSnap = snap;
    }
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
