// Run: node --test src/mudm_tools/viewers/viewer2d/js/deck/colorBy.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
    sectionLayer, pointLayer, splitCategories, categoryLabel, groupLabel, colorByEntries, firstEntry,
    valueLegend, rangeValue, shownNumber, hiddenNames, SECTION_TITLES,
} from './colorBy.mjs';
import { rampHex } from '../ValueRamp.js';

const cells = { id: 'cells', type: 'polygon', min_zoom: 0, max_zoom: 3 };
const nuclei = { id: 'nuclei', type: 'polygon', min_zoom: 0, max_zoom: 3 };
const transcripts = { id: 'transcripts', type: 'point', min_zoom: 1, max_zoom: 3 };
const meta = (layers, more = {}) => Object.assign({ vectors: { layers, feature_label: 'Gene' } }, more);

test('the Cells section draws the layer the facets name, else cells, else the first polygon layer', () => {
    assert.equal(sectionLayer(meta([transcripts, nuclei, cells])).id, 'cells');
    assert.equal(sectionLayer(meta([transcripts, nuclei, cells], { facets: { layer: 'nuclei' } })).id, 'nuclei');
    assert.equal(sectionLayer(meta([transcripts, nuclei, cells], { expression_lod: { enabled: true, layer: 'nuclei' } })).id, 'nuclei');
    assert.equal(sectionLayer(meta([transcripts, nuclei])).id, 'nuclei');
    assert.equal(sectionLayer(meta([transcripts])), null);
    assert.equal(sectionLayer(meta([])), null);
    assert.equal(sectionLayer({}), null);
    // a layer the facets name but the dataset does not have, and a placeholder layer that can never show
    assert.equal(sectionLayer(meta([cells], { facets: { layer: 'gone' } })).id, 'cells');
    assert.equal(sectionLayer(meta([{ id: 'cells', type: 'polygon', min_zoom: 5, max_zoom: 3 }])), null);
});

test('the points section is for the first point layer that can show', () => {
    assert.equal(pointLayer(meta([cells, transcripts])).id, 'transcripts');
    assert.equal(pointLayer(meta([cells])), null);
    assert.equal(pointLayer(meta([{ id: 'p', type: 'point', min_zoom: 4, max_zoom: 3 }])), null);
});

test('sections are titled by what the layer holds', () => {
    assert.equal(SECTION_TITLES.cells, 'Cells');
    assert.equal(SECTION_TITLES.nuclei, 'Nuclei');
    assert.equal(SECTION_TITLES.transcripts, 'Transcripts');
});

const TYPES = { categories: { 'T cell': { color: '#ff0000', genes: ['T cell'] }, 'B cell': { color: '#00ff00', genes: ['B cell'] } } };
const GROUPS = { default_color: '#777777', categories: { Immune: { color: '#ff0000', genes: ['CD3E', 'CD4'] }, Stroma: { color: '#0000ff', genes: ['COL1A1'] } } };

test('a category that lists itself is a category of features; any other is a group of names', () => {
    assert.deepEqual(splitCategories(TYPES, true), {
        features: [{ name: 'T cell', color: '#ff0000' }, { name: 'B cell', color: '#00ff00' }], groups: [],
    });
    assert.deepEqual(splitCategories(GROUPS, true), {
        features: [],
        groups: [{ name: 'Immune', color: '#ff0000' }, { name: 'Stroma', color: '#0000ff' }, { name: 'Other', color: '#777777' }],
    });
    const mixed = { categories: Object.assign({}, TYPES.categories, GROUPS.categories) };
    const s = splitCategories(mixed, true);
    assert.deepEqual(s.features.map((c) => c.name), ['T cell', 'B cell']);
    assert.deepEqual(s.groups.map((c) => c.name), ['Immune', 'Stroma', 'Other']);
    assert.equal(s.groups[2].color, '#888888');   // no default colour in the map
});

test('without a Cells section every category goes to the points section', () => {
    const s = splitCategories(TYPES, false);
    assert.deepEqual(s.features, []);
    assert.deepEqual(s.groups.map((c) => c.name), ['T cell', 'B cell', 'Other']);
});

test('no colour map, or an empty one, gives nothing', () => {
    assert.deepEqual(splitCategories(null, true), { features: [], groups: [] });
    assert.deepEqual(splitCategories({}, true), { features: [], groups: [] });
    assert.deepEqual(splitCategories({ categories: {} }, false), { features: [], groups: [] });
    assert.deepEqual(splitCategories({ categories: { X: {} } }, false).groups.map((c) => c.name), ['X', 'Other']);
});

test('the labels come from the dataset', () => {
    const typed = { vectors: { layers: [cells], feature_label: 'Cluster' } };
    assert.equal(categoryLabel(typed), 'Cluster');                                      // no point layer: the label names the categories
    assert.equal(categoryLabel(meta([cells, transcripts])), 'Cell type');
    assert.equal(categoryLabel({ vectors: { layers: [cells] } }), 'Cell type');
    assert.equal(groupLabel(meta([cells, transcripts]), GROUPS), 'Gene group');
    assert.equal(groupLabel({ vectors: { layers: [transcripts], feature_label: 'Cell type' } }, TYPES), 'Cell type');
    assert.equal(groupLabel({ vectors: { layers: [transcripts] } }, GROUPS), 'Gene group');
});

const GENES = { role: 'facets', facet: 'gene', href: 'genes.parquet', media_type: 'application/vnd.apache.parquet', name: 'genes' };
const PROTEINS = { role: 'facets', facet: 'protein', href: 'proteins.parquet', media_type: 'application/vnd.apache.parquet',
                   name: 'proteins', value: 'intensity', value_scale: 100 };

test('a layer has one section: cells drawn as points are not the points section too', () => {
    const cellPoints = { id: 'cells', type: 'point', min_zoom: 0, max_zoom: 2 };
    const spots = { id: 'transcripts', type: 'point', min_zoom: 0, max_zoom: 2 };
    const facets = { facets: { layer: 'cells', layout: 'long', storage: 'asset' } };
    // the facets' layer is the Cells section's layer whatever its type; the points section takes another point layer
    assert.equal(sectionLayer(meta([cellPoints], facets)).id, 'cells');
    assert.equal(pointLayer(meta([cellPoints], facets)), null);
    assert.equal(pointLayer(meta([cellPoints, spots], facets)).id, 'transcripts');
    assert.equal(pointLayer(meta([spots, cellPoints], facets)).id, 'transcripts');
    // points alone, no facets: no Cells section, and the points section is theirs as before
    assert.equal(sectionLayer(meta([cellPoints])), null);
    assert.equal(pointLayer(meta([cellPoints])).id, 'cells');
    // without a points section the categories are called by the dataset's own word
    assert.equal(categoryLabel({ vectors: { layers: [cellPoints], feature_label: 'Cluster' }, facets: facets.facets }), 'Cluster');
});

test('Color by offers None (the layer as it is), the categories, and one entry per store', () => {
    const none = colorByEntries(meta([cells]), []);
    assert.deepEqual(none.map((e) => [e.key, e.label, e.mode]), [['original', 'None', 'original']]);

    const typed = colorByEntries(meta([cells]), [{ name: 'T cell' }, { name: 'B cell' }], 'Cell type');
    assert.deepEqual(typed.map((e) => [e.key, e.label, e.mode]),
        [['original', 'None', 'original'], ['category', 'Cell type (2)', 'category']]);

    // long stores: the gene store first, whatever the order of the assets
    const long = colorByEntries(meta([cells], { facets: { layer: 'cells', layout: 'long', assets: [PROTEINS, GENES] } }), []);
    assert.deepEqual(long.map((e) => [e.key, e.label, e.mode]),
        [['original', 'None', 'original'], ['store:genes', 'Gene (range)', 'value'], ['store:proteins', 'Protein (range)', 'value']]);
    assert.equal(long[1].store.name, 'genes');
    assert.equal(long[1].primary, true);
    assert.equal(long[2].store.scale, 100);
    assert.equal(long[2].nameLabel, 'protein');

    // a wide store: one entry, its names are the columns
    const wide = colorByEntries(meta([cells], { facets: { layer: 'cells', layout: 'wide', fields: { CD8: 'float', CD4: 'float' } } }), []);
    assert.deepEqual(wide.map((e) => [e.key, e.label]), [['original', 'None'], ['wide', 'Marker (range)']]);
    assert.deepEqual(wide[1].names, ['CD4', 'CD8']);
    assert.equal(wide[1].nameLabel, 'marker');
    // a wide store without columns has nothing to colour by
    assert.equal(colorByEntries(meta([cells], { facets: { layout: 'wide', fields: {} } }), []).length, 1);
    // the wide store's own title names its entry
    const PARQUET = 'application/vnd.apache.parquet';
    const titled = colorByEntries(meta([cells], { facets: { layer: 'cells', layout: 'wide', fields: { CD8: 'float' },
        assets: [{ role: 'facets', name: 'markers', href: 'markers.parquet', media_type: PARQUET, layout: 'wide', title: 'Stain' }] } }), []);
    assert.deepEqual(titled.map((e) => [e.key, e.label]), [['original', 'None'], ['wide', 'Stain (range)']]);
    assert.equal(titled[1].nameLabel, 'stain');
    // a wide block that also has long stores offers them too: the gene store first, then the wide one, then the others
    const mixed = colorByEntries(meta([cells], { facets: { layer: 'cells', layout: 'wide', fields: { CD8: 'float' }, assets: [
        { role: 'facets', name: 'markers', href: 'markers.parquet', media_type: PARQUET, layout: 'wide' },
        { role: 'facets', name: 'proteins', href: 'proteins.parquet', media_type: PARQUET, layout: 'long', facet: 'protein', value: 'intensity' },
        { role: 'facets', name: 'expression', href: 'expression.parquet', media_type: PARQUET, layout: 'long', facet: 'gene' },
        { role: 'facets', name: 'terms', href: 'terms.parquet', media_type: PARQUET, layout: 'wide', key: 'gene', facet: 'gene' },
    ] } }), []);
    assert.deepEqual(mixed.map((e) => [e.key, e.label]),
        [['original', 'None'], ['store:expression', 'Gene (range)'], ['wide', 'Marker (range)'], ['store:proteins', 'Protein (range)']]);
    assert.equal(mixed[1].primary, true);
    assert.equal(mixed[1].store.href, 'expression.parquet');
});

test('the inline layouts offer the total and the names carried in the tiles', () => {
    const legacy = colorByEntries(meta([cells], { expression_lod: { enabled: true } }), []);
    assert.deepEqual(legacy.map((e) => [e.key, e.label, e.mode]),
        [['original', 'None', 'original'], ['inline:total', 'Total counts (range)', 'value'], ['inline:name', 'Gene (range)', 'value']]);
    assert.equal(legacy[1].total, true);
    assert.equal(legacy[2].inline, true);
    const inline = colorByEntries(meta([cells], { facets: { storage: 'inline' } }), []);
    assert.deepEqual(inline.map((e) => e.key), ['original', 'inline:total', 'inline:name']);
    assert.equal(colorByEntries(meta([cells], { expression_lod: { enabled: false } }), []).length, 1);
});

test('a dataset opens on its categories when it has them, else on None', () => {
    assert.equal(firstEntry(colorByEntries(meta([cells]), [{ name: 'T cell' }], 'Cell type')).key, 'category');
    assert.equal(firstEntry(colorByEntries(meta([cells], { facets: { layout: 'long', assets: [GENES] } }), [])).key, 'original');
});

test('the legend of a value shows five stops of the ramp, as the cells are coloured', () => {
    // Five stops of the ramp, then what is not filled: a cell with zero or without a value (and, while a range
    // is typed, one outside it). The lowest stop is the colour just above zero, so it is not labelled 0.
    const items = valueLegend(64, {});
    assert.deepEqual(items.map((i) => i.label), ['> 0', '1', '8', '27', '64', '0 or no value']);
    assert.deepEqual(items.map((i) => i.color), ['#2929e0', '#29e0e0', '#29e029', '#e0e029', '#e02929', '#1a1a1a']);
    assert.deepEqual(valueLegend(6400, { scale: 100 }).map((i) => i.label), ['> 0', '1', '8', '27', '64', '0 or no value']);
    // values below 1 keep three digits
    assert.deepEqual(valueLegend(0.0064, {}).map((i) => i.label), ['> 0', '0.0001', '0.0008', '0.0027', '0.0064', '0 or no value']);
    const ranged = valueLegend(64, { lo: 2 });
    assert.deepEqual(ranged[5], { label: '0, no value or out of range', color: '#1a1a1a' });
    assert.equal(ranged.length, 6);
    assert.equal(valueLegend(64, { hi: 2 })[5].label, '0, no value or out of range');
});

test('a number is shown short', () => {
    assert.equal(shownNumber(0), '0');
    assert.equal(shownNumber(143), '143');
    assert.equal(shownNumber(12345.6), '12346');
    assert.equal(shownNumber(2.2345), '2.23');
    assert.equal(shownNumber(0.015625), '0.0156');
});

test('a range input is a number in the store units, or nothing', () => {
    assert.equal(rangeValue('', null), null);
    assert.equal(rangeValue('  ', null), null);
    assert.equal(rangeValue('abc', null), null);
    assert.equal(rangeValue('3', null), 3);
    assert.equal(rangeValue(' 2.5 ', 100), 250);
    assert.equal(rangeValue('0', null), 0);
});

test('nothing ticked hides nothing; ticked names hide all the others', () => {
    const all = ['T cell', 'B cell', 'Other'];
    assert.deepEqual([...hiddenNames([{ names: all, ticked: new Set() }])], []);
    assert.deepEqual([...hiddenNames([{ names: all, ticked: new Set(['B cell']) }])].sort(), ['Other', 'T cell']);
    // two lists (categories of features, groups of names) hide together
    const two = hiddenNames([{ names: ['T cell', 'B cell'], ticked: new Set(['T cell']) }, { names: ['Immune', 'Other'], ticked: new Set() }]);
    assert.deepEqual([...two], ['B cell']);
});
