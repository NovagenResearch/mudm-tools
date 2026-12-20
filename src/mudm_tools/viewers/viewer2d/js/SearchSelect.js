// SearchSelect.js
//
// A search box in front of a <select> that has more options than a list is good for, such as a gene
// panel of thousands of names. The select stays on the page, hidden, and stays what the rest of the page
// reads and listens to: the box lists the select's options, and a choice sets the select's value and
// sends its `change` event.
//
//   const box = searchSelect(document.getElementById("gene-filter"));
//
// Typing lists the names that start with the text, then the names that contain it, a screenful at most.
// Arrow keys move the mark, Enter takes the marked name, Escape or leaving the box puts the choice back.
// With no text the list starts where the select's does, so a short list is used as before.

// How many names the list shows at once.
export const SHOWN = 50;

// The options to list for `text`: {shown: [{value, label, at}], total}. `at` is where the text is in the
// label (-1 with no text). A name that is the text comes first, then names that start with it, then names
// that contain it, each in the options' own order; `total` counts every match, listed or not.
export function matchOptions(options, text, limit = SHOWN) {
    const needle = String(text || "").trim().toLowerCase();
    if (!needle) {
        const shown = options.slice(0, limit).map((o) => ({ value: o.value, label: o.label, at: -1 }));
        return { shown, total: options.length };
    }
    const exact = [], starts = [], contains = [];
    let total = 0;
    for (const o of options) {
        const low = o.label.toLowerCase();
        const at = low.indexOf(needle);
        if (at < 0) continue;
        total++;
        const into = at > 0 ? contains : (low.length === needle.length ? exact : starts);
        if (into.length < limit) into.push({ value: o.value, label: o.label, at });
    }
    return { shown: exact.concat(starts, contains).slice(0, limit), total };
}

const boxes = new WeakMap();
let made = 0;

// The search box of `select`, made and put before it on the first call; the select is hidden.
// Returns {element, input, refresh(), setHidden(hidden)}: `refresh` after the options were rebuilt (a
// browser calls it by itself), `setHidden` to take the box away with a dataset that has nothing to choose.
export function searchSelect(select) {
    if (boxes.has(select)) return boxes.get(select);
    const doc = select.ownerDocument || document;
    const el = (tag, cls) => { const e = doc.createElement(tag); e.className = cls; return e; };

    const element = el("div", "search-select");
    const input = el("input", "search-select-input");
    const clear = el("button", "search-select-clear");
    const list = el("ul", "search-select-list");
    list.id = "search-select-list-" + (++made);
    list.hidden = true;
    list.setAttribute("role", "listbox");
    input.type = "text";
    input.autocomplete = "off";
    input.spellcheck = false;
    input.setAttribute("autocapitalize", "off");
    input.setAttribute("role", "combobox");
    input.setAttribute("aria-autocomplete", "list");
    input.setAttribute("aria-expanded", "false");
    input.setAttribute("aria-controls", list.id);
    for (const name of ["aria-label", "aria-labelledby"]) {
        const v = select.getAttribute(name);
        if (v) input.setAttribute(name, v);
    }
    clear.type = "button";
    clear.textContent = "×";
    clear.hidden = true;
    element.appendChild(input);
    element.appendChild(clear);
    element.appendChild(list);
    select.parentNode.insertBefore(element, select);
    select.style.display = "none";

    let options = null;   // the select's options as {value, label}, read once until they change
    let typed = "";       // the text the list is for
    let shown = [];       // the options listed, and their elements
    let items = [];
    let active = -1;      // the marked one, -1 for none
    let open = false;

    const all = () => {
        if (!options) options = Array.from(select.options || [], (o) => ({ value: o.value, label: o.textContent }));
        return options;
    };
    const chosen = () => {
        const o = select.options && select.options[select.selectedIndex];
        return o ? { value: o.value, label: o.textContent } : { value: select.value || "", label: select.value || "" };
    };
    // The option that stands for no choice ("All genes"), if the select has one.
    const none = () => all().find((o) => o.value === "");

    // The closed box: the name chosen, or the placeholder that names the choice of all.
    function sync() {
        const now = chosen(), no = none();
        input.value = no && now.value === "" ? "" : now.label;
        input.placeholder = no ? no.label : "";
        clear.title = no ? no.label : "";
        clear.setAttribute("aria-label", clear.title);
        clear.hidden = !no || now.value === "";
    }

    function mark() {
        items.forEach((li, i) => {
            if (i === active) li.classList.add("active"); else li.classList.remove("active");
            li.setAttribute("aria-selected", i === active ? "true" : "false");
        });
        const li = items[active];
        if (!li) { input.removeAttribute("aria-activedescendant"); return; }
        input.setAttribute("aria-activedescendant", li.id);
        // Keep the mark in sight by scrolling the list alone (scrollIntoView could move the page under it).
        if (li.offsetTop < list.scrollTop) list.scrollTop = li.offsetTop;
        else if (li.offsetTop + li.offsetHeight > list.scrollTop + list.clientHeight) {
            list.scrollTop = li.offsetTop + li.offsetHeight - list.clientHeight;
        }
    }

    function render() {
        const text = typed.trim();
        const found = matchOptions(all(), text, SHOWN);
        shown = found.shown;
        list.textContent = "";
        items = shown.map((o, i) => {
            const li = el("li", "search-select-option");
            li.id = list.id + "-" + i;
            li.dataset.index = String(i);
            li.setAttribute("role", "option");
            if (o.at < 0) li.textContent = o.label;
            else {
                const b = el("b", "");
                b.textContent = o.label.slice(o.at, o.at + text.length);
                if (o.at > 0) li.appendChild(doc.createTextNode(o.label.slice(0, o.at)));
                li.appendChild(b);
                if (o.at + text.length < o.label.length) li.appendChild(doc.createTextNode(o.label.slice(o.at + text.length)));
            }
            return list.appendChild(li);
        });
        const more = found.total - shown.length;
        if (more > 0 || !shown.length) {
            const li = el("li", "search-select-more");
            li.textContent = !shown.length ? "No match" : more + (text ? " more: keep typing" : " more: type to search");
            list.appendChild(li);
        }
        list.scrollTop = 0;
        active = text && shown.length ? 0 : -1;   // typed text marks its best match; the plain list marks none
        mark();
    }

    function show() {
        open = true;
        list.hidden = false;
        input.setAttribute("aria-expanded", "true");
        render();
    }
    // Open on the whole list: the box is emptied to type in, and shows the choice as its placeholder meanwhile.
    function begin() {
        const now = chosen();
        typed = "";
        input.value = "";
        if (now.value !== "") input.placeholder = now.label;
        show();
    }
    function close() {
        if (open) {
            open = false;
            list.hidden = true;
            list.textContent = "";
            shown = []; items = []; active = -1;
            input.setAttribute("aria-expanded", "false");
            input.removeAttribute("aria-activedescendant");
        }
        sync();
        if (doc.activeElement === input) input.select();   // still in the box: typing replaces the name
    }
    function take(value) {
        const changed = select.value !== value;
        if (changed) select.value = value;
        close();
        if (changed) select.dispatchEvent(new Event("change", { bubbles: true }));
    }
    function refresh() {
        options = null;
        if (open) render(); else sync();
    }

    input.addEventListener("focus", begin);
    input.addEventListener("click", () => { if (!open) begin(); });
    input.addEventListener("blur", close);
    input.addEventListener("input", () => { typed = input.value; show(); });
    input.addEventListener("keydown", (e) => {
        if (e.isComposing) return;
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault();
            if (!open) { begin(); return; }
            if (!shown.length) return;
            active = Math.max(0, Math.min(shown.length - 1, active + (e.key === "ArrowDown" ? 1 : -1)));
            mark();
        } else if (e.key === "Enter") {
            if (open && active >= 0) { e.preventDefault(); take(shown[active].value); }
        } else if (e.key === "Escape") {
            if (open) { e.preventDefault(); e.stopPropagation(); close(); }
        }
    });
    list.addEventListener("mousedown", (e) => {
        e.preventDefault();   // the focus stays in the box: a blur would close the list before the choice is made
        if (e.button) return;
        const li = e.target && e.target.closest && e.target.closest(".search-select-option");
        if (li) take(shown[Number(li.dataset.index)].value);
    });
    clear.addEventListener("click", () => take(""));
    select.addEventListener("change", () => { if (!open) sync(); });
    if (typeof MutationObserver === "function") new MutationObserver(refresh).observe(select, { childList: true });

    sync();
    const box = {
        element, input, refresh,
        setHidden(hidden) {
            if (hidden) close();
            element.style.display = hidden ? "none" : "";
        },
    };
    boxes.set(select, box);
    return box;
}
