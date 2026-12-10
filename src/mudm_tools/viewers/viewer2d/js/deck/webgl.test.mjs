import { test } from 'node:test';
import assert from 'node:assert/strict';
import { hasWebGL2, noWebGL2Note } from './webgl.mjs';

// A document whose canvases answer getContext(kind) with answer(kind). Every element made and every context
// asked for is recorded.
function canvasDocument(answer) {
    const doc = { made: [], asked: [] };
    doc.createElement = (tag) => {
        doc.made.push(tag);
        return { getContext: (...args) => { doc.asked.push(args); return answer(args[0]); } };
    };
    return doc;
}
// A WebGL2 context whose getExtension(name) answers with extensions[name], or null.
function gl(extensions = {}) {
    return { getExtension: (name) => (name in extensions ? extensions[name] : null) };
}

test('a canvas that gives a WebGL2 context: true', () => {
    assert.equal(hasWebGL2(canvasDocument(() => gl())), true);
});

test('getContext returns null: false', () => {
    assert.equal(hasWebGL2(canvasDocument(() => null)), false);
});

test('getContext throws: false', () => {
    assert.equal(hasWebGL2(canvasDocument(() => { throw new Error('the GPU process is gone'); })), false);
});

test('a document that cannot make a canvas: false', () => {
    assert.equal(hasWebGL2({ createElement() { throw new Error('no canvas'); } }), false);
});

test('one canvas is asked for webgl2 and nothing else', () => {
    for (const answer of [() => gl(), () => null, () => { throw new Error('refused'); }]) {
        const doc = canvasDocument(answer);
        hasWebGL2(doc);
        assert.deepEqual(doc.made, ['canvas']);
        assert.deepEqual(doc.asked, [['webgl2']]);
    }
});

test('the probe context is let go when the browser offers WEBGL_lose_context', () => {
    let lost = 0;
    const doc = canvasDocument(() => gl({ WEBGL_lose_context: { loseContext() { lost++; } } }));
    assert.equal(hasWebGL2(doc), true);
    assert.equal(lost, 1);
});

test('a missing or failing WEBGL_lose_context is harmless', () => {
    const contexts = [
        gl(),                                                                    // the extension is not offered
        {},                                                                      // no getExtension at all
        { getExtension() { throw new Error('context lost'); } },
        gl({ WEBGL_lose_context: { loseContext() { throw new Error('already lost'); } } }),
    ];
    for (const context of contexts) assert.equal(hasWebGL2(canvasDocument(() => context)), true);
});

// Elements that keep their text as text: setting innerHTML is a fault here.
function textDocument() {
    return {
        createElement(tag) {
            return {
                tag, className: '', textContent: '', href: '', children: [],
                appendChild(child) { this.children.push(child); return child; },
                set innerHTML(_) { throw new Error('text must not be read as HTML'); },
            };
        },
    };
}

test('the note: the sentence, then a link to the Leaflet page with the page\'s own query', () => {
    const note = noWebGL2Note(textDocument(), '?dataset=x&debug');
    assert.equal(note.className, 'no-webgl2');
    assert.deepEqual(note.children.map((c) => c.tag), ['p', 'a']);
    assert.equal(note.children[0].textContent, 'This viewer needs WebGL2, which this browser does not provide.');
    assert.equal(note.children[1].textContent, 'Open the Leaflet viewer');
    assert.equal(note.children[1].href, 'leaflet.html?dataset=x&debug');
});

test('without a query the link is the Leaflet page alone', () => {
    assert.equal(noWebGL2Note(textDocument(), '').children[1].href, 'leaflet.html');
    assert.equal(noWebGL2Note(textDocument(), undefined).children[1].href, 'leaflet.html');
});

test('the query is carried as it is, never as markup', () => {
    const note = noWebGL2Note(textDocument(), '?dataset=<b>x</b>');
    assert.equal(note.children[1].href, 'leaflet.html?dataset=<b>x</b>');
    assert.equal(note.children[1].textContent, 'Open the Leaflet viewer');
});
