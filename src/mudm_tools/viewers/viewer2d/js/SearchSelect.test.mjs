// The search box in front of a long <select>. Run: node --test SearchSelect.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { SHOWN, matchOptions, searchSelect } from "./SearchSelect.js";

const opts = (...labels) => labels.map((l) => ({ value: l === "All genes" ? "" : l, label: l }));
const labels = (r) => r.shown.map((o) => o.label);

// ---- which options are listed

test("no text lists the options from the start, in their order", () => {
    const r = matchOptions(opts("All genes", "ACTB", "CD4", "CD8A"), "");
    assert.deepEqual(labels(r), ["All genes", "ACTB", "CD4", "CD8A"]);
    assert.equal(r.total, 4);
    assert.deepEqual(r.shown.map((o) => o.at), [-1, -1, -1, -1]);
});

test("names that start with the text come first, then names that contain it, each in list order", () => {
    const r = matchOptions(opts("All genes", "ACD1", "CD4", "CD8A", "NCDN", "TP53", "CDK1"), "cd");
    assert.deepEqual(labels(r), ["CD4", "CD8A", "CDK1", "ACD1", "NCDN"]);
    assert.deepEqual(r.shown.map((o) => o.at), [0, 0, 0, 1, 1]);
    assert.equal(r.total, 5);
});

test("a name that is exactly the text comes before longer names that start with it", () => {
    const r = matchOptions(opts("CD40", "CD44", "CD4", "ACD4"), "cd4");
    assert.deepEqual(labels(r), ["CD4", "CD40", "CD44", "ACD4"]);
});

test("the text is matched without regard to case or to blanks around it", () => {
    assert.deepEqual(labels(matchOptions(opts("Actb", "ACTG1", "Bact"), "  aCt ")), ["Actb", "ACTG1", "Bact"]);
});

test("at most the limit is listed and the total says how many match", () => {
    const many = opts(...Array.from({ length: 300 }, (_, i) => "GENE_" + String(i).padStart(3, "0")));
    const r = matchOptions(many, "gene_");
    assert.equal(r.shown.length, SHOWN);
    assert.equal(r.total, 300);
    assert.equal(r.shown[0].label, "GENE_000");
    const few = matchOptions(many, "gene_", 5);
    assert.equal(few.shown.length, 5);
    // names that only contain the text do not push out names that start with it
    const mixed = matchOptions(opts("XA1", "XA2", "XA3", "A1", "A2"), "a", 3);
    assert.deepEqual(labels(mixed), ["A1", "A2", "XA1"]);
    assert.equal(mixed.total, 5);
});

test("nothing matches: nothing is listed", () => {
    const r = matchOptions(opts("ACTB", "CD4"), "zz");
    assert.deepEqual(r.shown, []);
    assert.equal(r.total, 0);
});

test("the value travels with the label", () => {
    const r = matchOptions([{ value: "", label: "All genes" }, { value: "g1", label: "Gene one" }], "one");
    assert.deepEqual(r.shown, [{ value: "g1", label: "Gene one", at: 5 }]);
});

// ---- the box on a page: a small stand-in for the browser's elements

function makeDocument() {
    const doc = { activeElement: null };
    const node = (tag) => {
        const listeners = {};
        const e = {
            nodeType: 1, tagName: tag.toUpperCase(), ownerDocument: doc, parentNode: null, childNodes: [], _text: "",
            id: "", className: "", hidden: false, value: "", placeholder: "", type: "", title: "", tabIndex: 0,
            style: {}, dataset: {}, attributes: {},
            get children() { return this.childNodes.filter((n) => n.nodeType === 1); },
            get textContent() { return this._text + this.childNodes.map((n) => n.textContent).join(""); },
            set textContent(t) { this.childNodes.forEach((n) => { n.parentNode = null; }); this.childNodes = []; this._text = String(t); },
            get classList() {
                const names = () => this.className.split(/\s+/).filter(Boolean);
                const set = (list) => { this.className = list.join(" "); };
                return {
                    contains: (c) => names().includes(c),
                    add: (c) => set([...new Set([...names(), c])]),
                    remove: (c) => set(names().filter((n) => n !== c)),
                    toggle: (c, on) => (on ? set([...new Set([...names(), c])]) : set(names().filter((n) => n !== c))),
                };
            },
            appendChild(n) { return this.insertBefore(n, null); },
            insertBefore(n, ref) {
                if (n.parentNode) n.parentNode.removeChild(n);
                const at = ref ? this.childNodes.indexOf(ref) : -1;
                if (at < 0) this.childNodes.push(n); else this.childNodes.splice(at, 0, n);
                n.parentNode = this;
                return n;
            },
            removeChild(n) { this.childNodes.splice(this.childNodes.indexOf(n), 1); n.parentNode = null; return n; },
            setAttribute(k, v) { this.attributes[k] = String(v); },
            getAttribute(k) { return k in this.attributes ? this.attributes[k] : null; },
            removeAttribute(k) { delete this.attributes[k]; },
            closest(selector) {
                const cls = selector.replace(/^\./, "");
                for (let n = this; n && n.nodeType === 1; n = n.parentNode) if (n.classList.contains(cls)) return n;
                return null;
            },
            querySelectorAll(sel) {
                const out = [];
                const walk = (p) => p.children.forEach((c) => { if (c.tagName === sel.toUpperCase()) out.push(c); walk(c); });
                walk(this);
                return out;
            },
            addEventListener(type, fn) { (listeners[type] ??= []).push(fn); },
            dispatchEvent(ev) { (listeners[ev.type] || []).slice().forEach((fn) => fn(ev)); return true; },
            fire(type, props = {}) {
                const ev = Object.assign({ type, target: e, defaultPrevented: false,
                    preventDefault() { this.defaultPrevented = true; }, stopPropagation() {} }, props);
                (listeners[type] || []).slice().forEach((fn) => fn(ev));
                return ev;
            },
            focus() { if (doc.activeElement === e) return; doc.activeElement = e; e.fire("focus"); },
            blur() { if (doc.activeElement !== e) return; doc.activeElement = null; e.fire("blur"); },
            select() { e.selected = true; },
            scrollIntoView() {},
        };
        if (tag === "select") {
            Object.defineProperty(e, "options", { get() { return this.children.filter((c) => c.tagName === "OPTION"); } });
            Object.defineProperty(e, "selectedIndex", { get() { return this.options.findIndex((o) => o.value === this.value); } });
        }
        return e;
    };
    doc.createElement = node;
    doc.createTextNode = (data) => ({ nodeType: 3, parentNode: null, textContent: String(data) });
    return doc;
}

function page(names, value = "") {
    const doc = makeDocument();
    const panel = doc.createElement("div");
    const select = doc.createElement("select");
    select.id = "gene-filter";
    panel.appendChild(select);
    const fill = (list) => {
        select.childNodes = [];
        ["", ...list].forEach((g) => {
            const o = doc.createElement("option");
            o.value = g; o.textContent = g || "All genes";
            select.appendChild(o);
        });
    };
    fill(names);
    select.value = value;
    const changes = [];
    select.addEventListener("change", () => changes.push(select.value));
    const box = searchSelect(select);
    const [input, clear, list] = box.element.children;
    const shown = () => list.children.filter((li) => li.classList.contains("search-select-option")).map((li) => li.textContent);
    const active = () => list.children.filter((li) => li.classList.contains("active")).map((li) => li.textContent);
    const type = (text) => { input.value = text; input.fire("input"); };
    const key = (k) => input.fire("keydown", { key: k });
    return { doc, panel, select, box, input, clear, list, shown, active, type, key, changes, fill };
}

const GENES = ["ACTB", "CD4", "CD40", "CD8A", "NCDN", "TP53"];

test("the box sits before the select, the select is hidden, and the box shows its choice", () => {
    const p = page(GENES, "CD4");
    assert.equal(p.panel.children[0], p.box.element);
    assert.equal(p.panel.children[1], p.select);
    assert.equal(p.select.style.display, "none");
    assert.equal(p.input.value, "CD4");
    assert.equal(p.clear.hidden, false);
    assert.equal(p.list.hidden, true);
    assert.equal(searchSelect(p.select), p.box);   // one box per select
});

test("with nothing chosen the box is empty and names the choice of all in its placeholder", () => {
    const p = page(GENES);
    assert.equal(p.input.value, "");
    assert.equal(p.input.placeholder, "All genes");
    assert.equal(p.clear.hidden, true);
});

test("focus opens the list from its start; typing narrows it and marks the first", () => {
    const p = page(GENES);
    p.input.focus();
    assert.equal(p.list.hidden, false);
    assert.deepEqual(p.shown(), ["All genes", ...GENES]);
    p.type("cd");
    assert.deepEqual(p.shown(), ["CD4", "CD40", "CD8A", "NCDN"]);
    assert.deepEqual(p.active(), ["CD4"]);
    assert.equal(p.input.getAttribute("aria-expanded"), "true");
    assert.equal(p.changes.length, 0);
});

test("Enter takes the marked name: the select gets it and says so once", () => {
    const p = page(GENES);
    p.input.focus();
    p.type("tp");
    const ev = p.key("Enter");
    assert.equal(ev.defaultPrevented, true);
    assert.equal(p.select.value, "TP53");
    assert.deepEqual(p.changes, ["TP53"]);
    assert.equal(p.input.value, "TP53");
    assert.equal(p.list.hidden, true);
    assert.equal(p.clear.hidden, false);
});

test("the arrow keys move the mark, and stop at the ends", () => {
    const p = page(GENES);
    p.input.focus();
    p.type("cd");
    p.key("ArrowDown"); assert.deepEqual(p.active(), ["CD40"]);
    p.key("ArrowDown"); p.key("ArrowDown"); p.key("ArrowDown"); assert.deepEqual(p.active(), ["NCDN"]);
    p.key("ArrowUp"); assert.deepEqual(p.active(), ["CD8A"]);
    p.key("Enter");
    assert.deepEqual(p.changes, ["CD8A"]);
});

test("a press on a listed name takes it and keeps the focus in the box", () => {
    const p = page(GENES);
    p.input.focus();
    p.type("act");
    const li = p.list.children[0];
    const ev = p.list.fire("mousedown", { target: li });
    assert.equal(ev.defaultPrevented, true);
    assert.deepEqual(p.changes, ["ACTB"]);
    assert.equal(p.doc.activeElement, p.input);
});

test("Escape and leaving the box close the list and put the choice back; nothing changes", () => {
    const p = page(GENES, "CD4");
    p.input.focus();
    p.type("zz");
    assert.deepEqual(p.shown(), []);
    p.key("Escape");
    assert.equal(p.list.hidden, true);
    assert.equal(p.input.value, "CD4");
    p.type("tp");
    assert.equal(p.list.hidden, false);
    p.input.blur();
    assert.equal(p.list.hidden, true);
    assert.equal(p.input.value, "CD4");
    assert.deepEqual(p.changes, []);
    assert.equal(p.select.value, "CD4");
});

test("Enter with nothing marked changes nothing", () => {
    const p = page(GENES, "CD4");
    p.input.focus();
    p.type("zz");
    p.key("Enter");
    assert.deepEqual(p.changes, []);
    assert.equal(p.select.value, "CD4");
});

test("the clear button goes back to all, and taking the choice already made says nothing", () => {
    const p = page(GENES, "CD4");
    p.clear.fire("click");
    assert.equal(p.select.value, "");
    assert.deepEqual(p.changes, [""]);
    assert.equal(p.input.value, "");
    assert.equal(p.clear.hidden, true);
    p.input.focus();
    p.key("ArrowDown");   // from no mark to the first: "All genes", the choice already made
    p.key("Enter");
    assert.deepEqual(p.changes, [""]);
});

test("a change of the select from elsewhere shows in the box", () => {
    const p = page(GENES);
    p.select.value = "NCDN";
    p.select.dispatchEvent({ type: "change" });
    assert.equal(p.input.value, "NCDN");
    assert.equal(p.clear.hidden, false);
});

test("new options are listed the next time: the box reads the select, it keeps no list of its own", () => {
    const p = page(GENES);
    p.fill(["ALPHA", "BETA"]);
    p.box.refresh();   // what the box does by itself in a browser when the options change
    p.input.focus();
    assert.deepEqual(p.shown(), ["All genes", "ALPHA", "BETA"]);
});

test("a long list shows its first names and says how many more there are", () => {
    const many = Array.from({ length: 18000 }, (_, i) => "GENE_" + String(i).padStart(5, "0"));
    const p = page(many);
    p.input.focus();
    assert.equal(p.shown().length, SHOWN);
    const more = p.list.children.filter((li) => li.classList.contains("search-select-more")).map((li) => li.textContent);
    assert.deepEqual(more, [`${18001 - SHOWN} more: type to search`]);
    p.type("gene_17999");
    assert.deepEqual(p.shown(), ["GENE_17999"]);
});

test("opening shows the choice as the placeholder and an empty box to type in; closing puts it back", () => {
    const p = page(GENES, "CD4");
    p.input.focus();
    assert.equal(p.input.value, "");
    assert.equal(p.input.placeholder, "CD4");
    assert.deepEqual(p.shown(), ["All genes", ...GENES]);
    assert.deepEqual(p.active(), []);
    p.key("Escape");
    assert.equal(p.input.value, "CD4");
    assert.equal(p.input.placeholder, "All genes");
    assert.equal(p.input.selected, true);   // the focus is still in the box: typing replaces the name
});

test("a click on the closed box with the focus in it opens the list again", () => {
    const p = page(GENES);
    p.input.focus();
    p.type("tp");
    p.key("Enter");
    assert.equal(p.list.hidden, true);
    p.input.fire("click");
    assert.equal(p.list.hidden, false);
    assert.equal(p.input.value, "");
    assert.equal(p.input.placeholder, "TP53");
    p.input.fire("click");   // open already: the text being typed stays
    p.type("ac");
    p.input.fire("click");
    assert.equal(p.input.value, "ac");
});

test("more matches than are listed, or none: the list says so", () => {
    const p = page(Array.from({ length: 300 }, (_, i) => "GENE_" + String(i).padStart(3, "0")));
    const notes = () => p.list.children.filter((li) => li.classList.contains("search-select-more")).map((li) => li.textContent);
    p.input.focus();
    p.type("gene_");
    assert.deepEqual(notes(), [`${300 - SHOWN} more: keep typing`]);
    p.type("gene_29");
    assert.equal(p.shown().length, 10);
    assert.deepEqual(notes(), []);
    p.type("zz");
    assert.deepEqual(notes(), ["No match"]);
});

test("the matched part of a name is set apart", () => {
    const p = page(GENES);
    p.input.focus();
    p.type("cd");
    const parts = (li) => li.childNodes.map((n) => [n.nodeType === 1 ? n.tagName : "text", n.textContent]);
    const rows = p.list.children.filter((li) => li.classList.contains("search-select-option"));
    assert.deepEqual(parts(rows[0]), [["B", "CD"], ["text", "4"]]);
    assert.deepEqual(parts(rows[3]), [["text", "N"], ["B", "CD"], ["text", "N"]]);
});

test("a select without a choice of all has no clear button, and the label of the select is the box's", () => {
    const doc = makeDocument();
    const panel = doc.createElement("div");
    const select = doc.createElement("select");
    select.setAttribute("aria-labelledby", "a-title");
    panel.appendChild(select);
    ["m1", "m2"].forEach((m) => { const o = doc.createElement("option"); o.value = m; o.textContent = m.toUpperCase(); select.appendChild(o); });
    select.value = "m2";
    const box = searchSelect(select);
    const [input, clear] = box.element.children;
    assert.equal(input.value, "M2");
    assert.equal(clear.hidden, true);
    assert.equal(input.getAttribute("aria-labelledby"), "a-title");
    assert.equal(input.getAttribute("role"), "combobox");
});

test("hidden with the select's dataset: the box goes and comes back", () => {
    const p = page(GENES);
    p.input.focus();
    p.box.setHidden(true);
    assert.equal(p.box.element.style.display, "none");
    assert.equal(p.list.hidden, true);
    p.box.setHidden(false);
    assert.equal(p.box.element.style.display, "");
});
