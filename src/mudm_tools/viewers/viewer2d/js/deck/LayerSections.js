// viewer2d/js/deck/LayerSections.js
//
// The Cells and the points sections of the deck.gl page's layer panel. They are the 3D viewer's controls, with
// its words and its markup, so the two viewers are worked the same way:
//
//   "Color by"   one choice of how the section's layer is coloured: Original, the dataset's categories, or the
//                values of a store (then a search box picks the name, and two inputs narrow the range). The
//                legend under it follows the choice.
//   "Filter by"  what is shown: nothing ticked shows everything, ticked names show only themselves.
//   "Opacity"    of the section's layer.
//
// This file makes the controls and says what was chosen (`on`); what a choice draws is the page's (main.js)
// and the style rules' (style.mjs). What a dataset offers is decided in colorBy.mjs.

import { searchSelect } from '../SearchSelect.js';
import { SECTION_TITLES, valueLegend, rangeValue, shownNumber } from './colorBy.mjs';

function el(tag, className, parent, text) {
    const e = document.createElement(tag);
    if (className) e.className = className;
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
}

function option(select, value, text) {
    const o = el('option', '', select, text);
    o.value = value;
    return o;
}

function empty(e) {
    while (e.firstChild) e.removeChild(e.firstChild);
}

/**
 * Every folding section of the panel remembers whether it is open, as the 3D sidebar's do. A browser that keeps
 * no storage leaves them as the page has them.
 */
export function rememberSections(panel) {
    for (const section of panel.querySelectorAll('details.section')) {
        const key = 'mudm2d-section-' + section.getAttribute('data-section');
        let saved = null;
        try { saved = localStorage.getItem(key); } catch (_) { /* no storage */ }
        if (saved !== null) section.open = saved === 'open';
        section.addEventListener('toggle', () => {
            try { localStorage.setItem(key, section.open ? 'open' : 'closed'); } catch (_) { /* no storage */ }
        });
    }
}

// A read-only legend: a title and one row per item ({label, color}). Nothing to show hides it.
function legend(parent) {
    const box = el('div', 'color-legend', parent);
    box.style.display = 'none';
    return {
        element: box,
        // `name`: the title is a name of the data (a gene, a marker), shown as it is written.
        show(title, items, name = false) {
            empty(box);
            if (!items || !items.length) { box.style.display = 'none'; return; }
            el('h4', name ? 'legend-name' : '', box, title);
            for (const item of items) {
                const row = el('div', 'legend-item', box);
                el('span', 'legend-swatch', row).style.background = item.color;
                el('span', 'legend-label', row, item.label).title = item.label;
            }
            box.style.display = '';
        },
    };
}

/**
 * "Filter by": a select of the lists and, for the chosen one, a value search, All, Clear and a tick list. A list
 * is {key, label, values: [{name, color}], ticked: Set}; `ticked` is what the caller reads, and `changed()` is
 * called after every change of it. One list filters at a time: choosing another, or none, unticks the rest.
 */
function filterBy(parent, lists, changed) {
    const row = el('div', 'feature-filter-row', parent);
    const select = el('select', 'feature-filter-select', row);
    select.setAttribute('aria-label', 'Filter by');
    option(select, '', 'Filter by...');
    for (const list of lists) option(select, list.key, `${list.label} (${list.values.length})`);
    select.value = '';
    const box = el('div', 'feature-filter-values', row);

    select.addEventListener('change', () => {
        const chosen = lists.find((l) => l.key === select.value) || null;
        let dropped = false;
        for (const l of lists) if (l !== chosen && l.ticked.size) { l.ticked.clear(); dropped = true; }
        empty(box);
        if (chosen) show(chosen);
        if (dropped) changed();
    });

    function show(list) {
        const search = el('input', 'filter-value-search', box);
        search.type = 'text';
        search.placeholder = `Search ${list.label.toLowerCase()}...`;
        search.setAttribute('aria-label', `Search ${list.label.toLowerCase()}`);
        const buttons = el('div', 'filter-btn-row', box);
        const all = el('button', 'filter-toggle-btn', buttons, 'All');
        const clear = el('button', 'filter-toggle-btn', buttons, 'Clear');
        all.type = clear.type = 'button';
        const items = el('div', 'filter-value-list', box);
        const rows = list.values.map((v) => {
            const label = el('label', 'filter-value-item', items);
            const tick = el('input', '', label);
            tick.type = 'checkbox';
            tick.checked = list.ticked.has(v.name);
            if (v.color) el('span', 'legend-swatch', label).style.background = v.color;
            el('span', '', label, v.name).title = v.name;
            tick.addEventListener('change', () => {
                if (tick.checked) list.ticked.add(v.name); else list.ticked.delete(v.name);
                changed();
            });
            return { label, tick, name: v.name, low: v.name.toLowerCase() };
        });
        all.addEventListener('click', () => {
            for (const r of rows) {
                if (r.label.style.display === 'none') continue;   // All ticks what the search shows
                r.tick.checked = true;
                list.ticked.add(r.name);
            }
            changed();
        });
        clear.addEventListener('click', () => {
            for (const r of rows) { r.tick.checked = false; list.ticked.delete(r.name); }
            changed();
        });
        search.addEventListener('input', () => {
            const q = search.value.toLowerCase().trim();
            for (const r of rows) r.label.style.display = (!q || r.low.includes(q)) ? '' : 'none';
        });
    }
    return row;
}

/**
 * Fill the Cells section for a dataset and show it; `null` for `layer` hides it.
 *
 *   host        {section, title, body}: the section, its summary and the element its controls go in
 *   layer       the layer it draws (a descriptor entry)
 *   entries     what "Color by" lists (colorBy.mjs, colorByEntries); `first` is the one it opens on
 *   categories  {label, values: [{name, color}]}: the categories of features, for the legend and "Filter by"
 *   lists       the page's filter lists: this section adds its own ({names, ticked})
 *   on          what the page does with a choice:
 *                 colorBy(entry)       the entry chosen; a store entry draws as Original until a name is in
 *                 names(entry)         -> Promise of the names of a store entry
 *                 name(entry, name)    -> Promise of {max, scale} once the name's values are drawn, null when
 *                                         another choice was made since ('' for the entry without names)
 *                 range(lo, hi)        the range inputs, in the store's units (null: no limit)
 *                 outlines(on), opacity(share), filter()
 */
export function buildCells(host, { layer, entries, first, categories, lists, on }) {
    empty(host.body);
    host.section.hidden = !layer;
    if (!layer) return;
    host.title.textContent = SECTION_TITLES[layer.id] || layer.id;

    if (layer.type !== 'point') {   // a point has no outline to switch off: the layer's row shows and hides it
        const outlines = el('label', 'layer-toggle outline-toggle', host.body);
        const outlineBox = el('input', '', outlines);
        outlineBox.type = 'checkbox';
        outlineBox.checked = true;
        outlines.appendChild(document.createTextNode('Outlines'));
        outlineBox.addEventListener('change', () => { on.outlines(outlineBox.checked); });
    }

    if (entries.length > 1) colorBy(host.body, { entries, first, categories, on });

    if (categories.values.length) {
        const list = { key: 'category', label: categories.label, values: categories.values,
                       names: categories.values.map((v) => v.name), ticked: new Set() };
        lists.push(list);
        filterBy(host.body, [list], on.filter);
    }

    const opacity = el('label', 'opacity-row', host.body);
    el('span', 'control-label', opacity, 'Opacity');
    const slider = el('input', 'opacity-slider', opacity);
    slider.type = 'range';
    slider.min = '0'; slider.max = '100'; slider.step = '1'; slider.value = '100';
    const share = el('span', 'opacity-label', opacity, '100%');
    slider.addEventListener('input', () => {
        share.textContent = slider.value + '%';
        on.opacity(Number(slider.value) / 100);
    });
}

function colorBy(parent, { entries, first, categories, on }) {
    const block = el('div', 'color-by', parent);
    el('div', 'control-label', block, 'Color by');
    const select = el('select', 'color-by-select', block);
    select.id = 'color-by-select';
    select.setAttribute('aria-label', 'Color by');
    for (const e of entries) option(select, e.key, e.label);
    select.value = first.key;

    // The names of a store entry: a search box over a select, as the gene filter is.
    const nameSelect = el('select', 'color-by-name', block);
    nameSelect.id = 'color-by-name';
    const nameBox = searchSelect(nameSelect);
    nameBox.setHidden(true);
    const range = el('div', 'color-by-range', block);
    range.style.display = 'none';
    const key = legend(block);

    let turn = 0;          // every choice takes a number: an answer to an earlier choice is dropped
    let entry = first;

    function names(list, word) {
        empty(nameSelect);
        option(nameSelect, '', `Select ${word}…`);
        for (const n of list) option(nameSelect, n, n);
        nameSelect.value = '';
        nameSelect.setAttribute('aria-label', `Color by: ${word}`);
        nameBox.refresh();
    }

    // The values on show: the range inputs with what the ramp spans, and the legend.
    function values(title, got, name = false) {
        const scale = got.scale || null;
        empty(range);
        const row = el('div', 'filter-numeric-row', range);
        const input = (sign, hint) => {
            el('span', 'filter-numeric-label', row, sign);
            const box = el('input', 'filter-numeric-input', row);
            box.type = 'number';
            box.placeholder = hint;
            box.setAttribute('aria-label', hint);
            return box;
        };
        const low = input('≥', 'min'), high = input('≤', 'max');
        el('div', 'filter-range-hint', range, `Range: 0 – ${shownNumber(scale ? got.max / scale : got.max)}`);
        const apply = () => {
            const lo = rangeValue(low.value, scale), hi = rangeValue(high.value, scale);
            on.range(lo, hi);
            key.show(title, valueLegend(got.max, { lo, hi, scale }), name);
        };
        low.addEventListener('change', apply);
        high.addEventListener('change', apply);
        range.style.display = '';
        key.show(title, valueLegend(got.max, { scale }), name);
    }

    async function choose(next) {
        const mine = ++turn;
        entry = next;
        on.colorBy(entry);
        nameBox.setHidden(true);
        range.style.display = 'none';
        key.show(null, null);
        if (entry.mode === 'category') {
            key.show(categories.label, categories.values.map((v) => ({ label: v.name, color: v.color })));
            return;
        }
        if (entry.mode !== 'value') return;
        if (entry.total) {
            const got = await on.name(entry, '');
            if (mine === turn && got) values(entry.label.replace(/ \(range\)$/, ''), got);
            return;
        }
        names([], entry.nameLabel);
        nameBox.setHidden(false);
        let list = [];
        try { list = (await on.names(entry)) || []; } catch (e) { console.warn(`The names of ${entry.label} could not be read:`, e); }
        if (mine === turn) names(list, entry.nameLabel);
    }

    select.addEventListener('change', () => {
        choose(entries.find((e) => e.key === select.value) || entries[0]);
    });
    nameSelect.addEventListener('change', async () => {
        const mine = ++turn, name = nameSelect.value;
        range.style.display = 'none';
        key.show(null, null);
        const got = await on.name(entry, name);
        if (mine === turn && name && got) values(name, got, true);
    });

    choose(first);
}

// The gene filter's select keeps one listener for good; what it calls is the shown dataset's.
const picked = new WeakMap();

/**
 * Fill the points section for a dataset and show it; `null` for `layer` hides it. Returns {names(list)}: the
 * dataset's names come when they have been read, and without any the name filter is not shown.
 *
 *   host    {section, title, body, select}: `select` is the name filter's select (it keeps its id and events)
 *   layer   the point layer
 *   all     the first option's text ("All genes")
 *   groups  {label, values: [{name, color}]}: the groups of names, for "Filter by" and the legend
 *   lists   the page's filter lists: this section adds its own
 *   on      nameFilter(name), filter()
 */
export function buildPoints(host, { layer, all, groups, lists, on }) {
    const select = host.select;
    const box = searchSelect(select);
    if (!picked.has(select)) {
        const holder = { call: null };
        picked.set(select, holder);
        select.addEventListener('change', () => { if (holder.call) holder.call(select.value); });
    }
    picked.get(select).call = layer ? on.nameFilter : null;
    const names = (list) => {
        empty(select);
        option(select, '', all);
        for (const n of list) option(select, n, n);
        select.value = '';
        box.refresh();
        box.setHidden(!layer || !list.length);
    };
    names([]);

    let extra = host.body.querySelector('.points-extra');
    if (!extra) extra = el('div', 'points-extra', host.body);
    empty(extra);
    host.section.hidden = !layer;
    if (!layer) return { names() {} };
    host.title.textContent = SECTION_TITLES[layer.id] || layer.id;

    if (groups.values.length) {
        const list = { key: 'group', label: groups.label, values: groups.values,
                       names: groups.values.map((v) => v.name), ticked: new Set() };
        lists.push(list);
        filterBy(extra, [list], on.filter);
        legend(extra).show(groups.label, groups.values.map((v) => ({ label: v.name, color: v.color })));
    }
    return { names };
}
