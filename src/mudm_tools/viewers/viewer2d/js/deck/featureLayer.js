// viewer2d/js/deck/featureLayer.js
//
// The layer that draws one vector tile: deck.gl's GeoJsonLayer, with the polygons' outlines drawn as plain
// one-pixel GPU lines.
//
// Why: deck.gl draws a polygon's outline as a path, a strip of triangles per segment that it works out for every
// frame. Cell boundaries are one pixel wide and there are millions of segments in view at a coarse zoom: with
// paths a frame took 40 ms where the fills alone take under 8 (63,000 cells, 3.8 million vertices). A line
// needs its two end points and nothing else. Line features and point outlines are still deck.gl's own.
//
// The outline layer is the fill layer's twin: the same vertices, colours from getLineColor, and segment indices
// (edges.mjs) where the fill has triangles. Only binary tile data takes this path (what MVTLayer gives with
// `binary: true`); with anything else the layer is a plain GeoJsonLayer.
import { edgeIndices } from './edges.mjs';

const D = globalThis.deck;

class PolygonEdgeLayer extends D.SolidPolygonLayer {
    _getModels() {
        const models = super._getModels();
        if (models.topModel) models.topModel.setTopology('line-list');
        return models;
    }
}
PolygonEdgeLayer.layerName = 'PolygonEdgeLayer';

// Per fill data (one per tile, kept while the tile is): the outline's data, so that it stays the same object
// from one render to the next and deck.gl does not rebuild its buffers.
const _edgeData = new WeakMap();

export class TileFeaturesLayer extends D.GeoJsonLayer {
    _edges() {
        const fill = this.state.layerProps && this.state.layerProps.polygons;
        const polygons = this.props.data && this.props.data.polygons;
        if (!this.state.binary || !fill || !fill.data || !fill.data.attributes || !polygons || !polygons.positions ||
            !polygons.primitivePolygonIndices) return null;
        let data = _edgeData.get(fill.data);
        if (!data) {
            const indices = edgeIndices(polygons.primitivePolygonIndices.value, polygons.positions.value, polygons.positions.size);
            data = Object.assign({}, fill.data, { attributes: Object.assign({}, fill.data.attributes, { indices }) });
            _edgeData.set(fill.data, data);
        }
        return data.attributes.indices.length ? { fill, data } : null;
    }

    // The polygons' outlines are drawn here, not as paths.
    shouldRenderSubLayer(id, data) {
        if (id === 'polygons-stroke' && this._edges()) return false;
        return super.shouldRenderSubLayer(id, data);
    }

    renderLayers() {
        const layers = super.renderLayers();
        const edges = this.props.stroked && !this.props.extruded ? this._edges() : null;
        if (!edges) return layers;
        const triggers = this.props.updateTriggers || {};
        // Where deck.gl has the outlines: over the fills, under the lines and the points of the tile.
        return [layers[0], new PolygonEdgeLayer(
            this.getSubLayerProps({ id: 'polygons-edges', updateTriggers: { getFillColor: triggers.getLineColor } }),
            edges.fill,
            {
                data: edges.data,
                getFillColor: this.getSubLayerAccessor(this.props.getLineColor),
                filled: true, extruded: false, wireframe: false,
                pickable: false,   // a polygon answers the pointer through its fill
            }), layers.slice(1)];
    }
}
TileFeaturesLayer.layerName = 'TileFeaturesLayer';
