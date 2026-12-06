// viewer2d/js/SelectValueCache.mjs
//
// The value of a <select>, held for the rest of the current turn of the event loop.
//
// A browser finds a select's value by scanning its options up to the selected one (all of them when
// none is selected). Code that runs once per feature, such as a vector tile style rule, must not ask
// the element each time: with a panel of thousands of names, one filter change over a few hundred
// thousand points then takes minutes.
//
// The first read in a turn asks the element; later reads in that turn reuse the answer. The answer
// is dropped at the end of the turn (a microtask), so a value set without an event, as when the
// options are rebuilt for another dataset, is seen by the next turn. A `change` event on the element
// drops it at once, before any listener on the element runs: the cache listens on the element's
// document in the capture phase.
export class SelectValueCache {
    constructor(select) {
        this._select = select || null;
        this._value = "";
        this._fresh = false;
        const doc = this._select && this._select.ownerDocument;
        if (doc) {
            doc.addEventListener("change", (e) => {
                if (e.target === this._select) this.invalidate();
            }, true);
        }
    }

    get value() {
        if (!this._fresh) {
            this._value = this._select ? this._select.value : "";
            this._fresh = true;
            queueMicrotask(() => { this._fresh = false; });
        }
        return this._value;
    }

    invalidate() {
        this._fresh = false;
    }
}
