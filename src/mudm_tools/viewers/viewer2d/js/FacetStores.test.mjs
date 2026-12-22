import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  longStores, primaryStore, furtherStores, cacheKey, rampMax, shownValue, hoverLabel, rowSpan, latestOnly,
  sameSelection,
} from './FacetStores.mjs';
import { tileModelToMetadata } from './descriptor.js';

const PARQUET = 'application/vnd.apache.parquet';

// A block as a converter writes it for a bundle with gene and protein rows (invented names; BBB2 is in both).
const geneAsset = {
  role: 'facets', name: 'expression', href: 'facets/expression.parquet', media_type: PARQUET,
  facet: 'gene', layout: 'long', key: 'cell_id', layer: 'cells', value: 'count',
  terms: { href: 'facets/expression_terms.parquet', media_type: PARQUET, key: 'gene', rows: 3 },
};
const proteinAsset = {
  role: 'facets', name: 'protein', href: 'facets/protein.parquet', media_type: PARQUET,
  facet: 'protein', layout: 'long', key: 'cell_id', layer: 'cells', value: 'intensity',
  value_metric: 'mean intensity per cell', value_scale: 10,
  terms: { href: 'facets/protein_terms.parquet', media_type: PARQUET, key: 'protein', rows: 2 },
};
const zarrAsset = {
  role: 'facets', name: 'expression_zarr', href: 'facets/expression.zarr', media_type: 'application/vnd+zarr',
  facet: 'gene', layout: 'csc', key: 'cell_id',
};
const twoStores = {
  layer: 'cells', key: 'cell_id', storage: 'asset', layout: 'long',
  fieldenums: { gene: ['AAA1', 'BBB2', 'CCC3'], protein: ['BBB2', 'DDD4'] },
  assets: [geneAsset, proteinAsset, zarrAsset],
};

test('a two-store block gives the gene store and the protein store, each with its own columns', () => {
  const stores = longStores(twoStores);
  assert.deepEqual(stores.map((s) => s.name), ['expression', 'protein']);
  const [gene, protein] = stores;
  assert.equal(gene.href, 'facets/expression.parquet');
  assert.equal(gene.key, 'cell_id');
  assert.equal(gene.nameColumn, 'gene');
  assert.equal(gene.valueColumn, 'count');
  assert.deepEqual(gene.names, ['AAA1', 'BBB2', 'CCC3']);
  assert.equal(gene.scale, null);
  assert.equal(protein.href, 'facets/protein.parquet');
  assert.equal(protein.nameColumn, 'protein');
  assert.equal(protein.valueColumn, 'intensity');
  assert.deepEqual(protein.names, ['BBB2', 'DDD4']);
  assert.equal(protein.scale, 10);
  assert.equal(protein.metric, 'mean intensity per cell');
  assert.equal(protein.label, 'Protein');
  assert.deepEqual(protein.terms, proteinAsset.terms);
});

test('the gene store is the primary one and every other long store is a further one', () => {
  const stores = longStores(twoStores);
  assert.equal(primaryStore(stores).name, 'expression');
  assert.deepEqual(furtherStores(stores).map((s) => s.name), ['protein']);
});

test('a block with the gene store alone has no further store', () => {
  const stores = longStores({ ...twoStores, assets: [geneAsset] });
  assert.equal(stores.length, 1);
  assert.equal(primaryStore(stores).name, 'expression');
  assert.deepEqual(furtherStores(stores), []);
});

test('an asset written before stores described themselves reads as a count store named after its file', () => {
  const old = { role: 'facets', href: 'facets/expression.parquet', media_type: PARQUET, facet: 'gene', layout: 'long' };
  const [store] = longStores({ layer: 'cells', key: 'cell_id', layout: 'long', assets: [old] });
  assert.equal(store.name, 'expression');
  assert.equal(store.key, 'cell_id');
  assert.equal(store.valueColumn, 'count');
  assert.equal(store.names, null);
});

test('wide stores, stores that are not Parquet and a missing block give no long store', () => {
  const wide = { role: 'facets', name: 'markers', href: 'facets/markers.parquet', media_type: PARQUET, layout: 'wide' };
  assert.deepEqual(longStores({ layout: 'wide', assets: [wide] }), []);
  assert.deepEqual(longStores({ layout: 'long', assets: [zarrAsset] }), []);
  assert.deepEqual(longStores(null), []);
  assert.deepEqual(longStores({}), []);
});

test('an asset title is the label when given', () => {
  const [store] = longStores({ assets: [{ ...proteinAsset, title: 'Surface proteins' }] });
  assert.equal(store.label, 'Surface proteins');
});

test('a gene and a protein of the same name get different cache keys, and so do two datasets', () => {
  const [gene, protein] = longStores(twoStores);
  assert.notEqual(cacheKey('one', gene, 'BBB2'), cacheKey('one', protein, 'BBB2'));
  assert.notEqual(cacheKey('one', gene, 'BBB2'), cacheKey('two', gene, 'BBB2'));
  assert.equal(cacheKey('one', gene, 'BBB2'), cacheKey('one', gene, 'BBB2'));
});

test('the ramp of a count store ends at the largest value, and at 1 when there is none', () => {
  const [gene] = longStores(twoStores);
  assert.equal(rampMax([1, 4, 2, 250], gene), 250);
  assert.equal(rampMax([], gene), 1);
  assert.equal(rampMax(new Map([['a', 3], ['b', 7]]).values(), gene), 7);
});

test('the ramp of any other store ends at the 99th percentile of its positive values', () => {
  const [, protein] = longStores(twoStores);
  const values = [];
  for (let i = 1; i <= 200; i++) values.push(i);
  values.push(0, 0, 1000000);   // zeros do not count; one bright cell does not set the end
  // 201 positive values: the 99th percentile is the ceil(0.99 * 201) = 199th smallest
  assert.equal(rampMax(values, protein), 199);
  assert.equal(rampMax([5], protein), 5);
  assert.equal(rampMax([0, 0], protein), 1);
  assert.equal(rampMax([], protein), 1);
});

test('a column of a wide store ends the same way, also when every value is below 1', () => {
  const values = [0];
  for (let i = 1; i <= 100; i++) values.push(i / 100000);   // 0.00001 .. 0.001
  values.push(0.5);                                          // one bright cell
  assert.equal(rampMax(values, {}), 100 / 100000);           // 101 positive values: the 100th smallest
  assert.equal(rampMax([0, 0.002, 0.03], {}), 0.03);
  assert.equal(rampMax([0, 0], {}), 1);
});

test('a stored value is shown divided by the store scale', () => {
  const [gene, protein] = longStores(twoStores);
  assert.equal(shownValue(125, protein), 12.5);
  assert.equal(shownValue(3, gene), 3);
  assert.equal(shownValue(undefined, protein), 0);
  assert.equal(shownValue(null, gene), 0);
});

test('the hover row of the gene store keeps its label; another store names its kind and its metric', () => {
  const [gene, protein] = longStores(twoStores);
  assert.equal(hoverLabel(gene, 'BBB2'), 'BBB2 (facet)');
  assert.equal(hoverLabel(protein, 'BBB2'), 'BBB2 (protein, mean intensity per cell)');
  const [plain] = longStores({ assets: [{ ...proteinAsset, value_metric: undefined }] });
  assert.equal(hoverLabel(plain, 'DDD4'), 'DDD4 (protein)');
});

// Row groups as the Parquet footer gives them: sorted by the name column, row counts as BigInt.
function group(n, lo, hi, column = 'protein') {
  const statistics = lo == null ? undefined : { min_value: lo, max_value: hi };
  return { num_rows: BigInt(n), columns: [
    { meta_data: { path_in_schema: ['cell_id'] } },
    { meta_data: { path_in_schema: [column], statistics } },
  ] };
}

test('the row span covers the row groups whose statistics include the name', () => {
  const groups = [group(100, 'AAA', 'BBB2'), group(50, 'BBB2', 'CCC'), group(70, 'DDD4', 'ZZZ')];
  assert.deepEqual(rowSpan(groups, 'protein', 'BBB2'), [0, 150]);
  assert.deepEqual(rowSpan(groups, 'protein', 'DDD4'), [150, 220]);
  assert.equal(rowSpan(groups, 'protein', 'CCD'), null);
});

test('statistics as bytes are read as text, and a group without statistics is always read', () => {
  const bytes = (s) => new TextEncoder().encode(s);
  const groups = [group(10, bytes('AAA'), bytes('BBB')), group(20, null), group(30, bytes('XXX'), bytes('ZZZ'))];
  assert.deepEqual(rowSpan(groups, 'protein', 'AAB'), [0, 30]);
  assert.deepEqual(rowSpan(groups, 'protein', 'YYY'), [10, 60]);
});

test('the descriptor keeps what a store asset says about itself', () => {
  const tj = {
    name: 'invented',
    vector_layers: [{ id: 'cells', fieldenums: twoStores.fieldenums }],
    assets: [
      { role: 'vector', href: 'vectors/{z}/{x}/{y}.pbf' },
      { ...geneAsset, storage: 'asset' },
      { ...proteinAsset, title: 'Surface proteins' },
      zarrAsset,
    ],
  };
  const meta = tileModelToMetadata(tj);
  const stores = longStores(meta.facets);
  assert.deepEqual(stores.map((s) => s.name), ['expression', 'protein']);
  const protein = stores[1];
  assert.equal(protein.valueColumn, 'intensity');
  assert.equal(protein.scale, 10);
  assert.equal(protein.metric, 'mean intensity per cell');
  assert.equal(protein.label, 'Surface proteins');
  assert.deepEqual(protein.names, ['BBB2', 'DDD4']);
  assert.deepEqual(protein.terms, proteinAsset.terms);
});

// "The latest selection wins": every load of a selection takes a number, and a result is used only while
// its number is still the latest one handed out.
test('only the number handed out last is the latest', () => {
    const latest = latestOnly();
    const first = latest.next();
    assert.equal(latest.isLatest(first), true);
    const second = latest.next();
    assert.equal(latest.isLatest(first), false);
    assert.equal(latest.isLatest(second), true);
});

test('two counters do not share their numbers', () => {
    const a = latestOnly(), b = latestOnly();
    const ka = a.next();
    b.next(); b.next();
    assert.equal(a.isLatest(ka), true);
});

test('of two selections in flight the later one is shown, whichever answers first', async () => {
    const wait = (ms, value) => new Promise((resolve) => setTimeout(() => resolve(value), ms));
    for (const [slowMs, fastMs] of [[30, 1], [1, 30]]) {
        const latest = latestOnly();
        let shown = null;
        const load = async (name, ms) => {
            const k = latest.next();
            const values = await wait(ms, name + ' values');
            if (latest.isLatest(k)) shown = values;
            return latest.isLatest(k);
        };
        const results = await Promise.all([load('first', slowMs), load('second', fastMs)]);
        assert.deepEqual(results, [false, true]);
        assert.equal(shown, 'second values');
    }
});

// The hover row: the values loaded last are shown for the selection they were loaded for, and for no other.
test('the values loaded last belong to the same dataset, store and name only', () => {
    const [gene, protein] = longStores(twoStores);
    const loaded = { datasetId: 'one', store: gene, name: 'BBB2' };
    assert.equal(sameSelection(loaded, 'one', gene, 'BBB2'), true);
    assert.equal(sameSelection(loaded, 'one', gene, 'AAA1'), false);      // another name
    assert.equal(sameSelection(loaded, 'one', protein, 'BBB2'), false);   // another store, the same name
    assert.equal(sameSelection(loaded, 'one', null, 'BBB2'), false);      // no store selected
    assert.equal(sameSelection(loaded, 'two', gene, 'BBB2'), false);      // another dataset
    assert.equal(sameSelection(null, 'one', gene, 'BBB2'), false);        // nothing loaded yet
    assert.equal(sameSelection(undefined, 'one', gene, 'BBB2'), false);
});

test('a store is known by its name, as the value cache knows it, so a descriptor read again finds it', () => {
    const [gene] = longStores(twoStores);
    const [again] = longStores(twoStores);
    assert.notEqual(gene, again);
    assert.equal(sameSelection({ datasetId: 'one', store: gene, name: 'BBB2' }, 'one', again, 'BBB2'), true);
});
