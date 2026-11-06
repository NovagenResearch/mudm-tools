// viewer2d/js/PropertiesPanel.js
//
// A panel beside the map listing a dataset's own properties (the descriptor's `mudm:properties`, carried as
// `metadata.properties`). A flat object is shown as label-value rows; an object of objects as titled sections
// in their order. Every label and value is set with `textContent`, never parsed as HTML.
//
// `propertyRows` is pure (no DOM) so it can be imported and tested in Node.

function _isPlainObject(v) {
    return v !== null && typeof v === "object" && !Array.isArray(v);
}

function _valueText(v) {
    if (v === null || v === undefined) return "";
    if (typeof v === "object") return JSON.stringify(v);
    return String(v);
}

// properties -> Array<{section, label, value}>; `section` is null for rows outside any section.
export function propertyRows(properties) {
    if (!_isPlainObject(properties)) return [];
    const rows = [];
    for (const [key, val] of Object.entries(properties)) {
        if (_isPlainObject(val)) {
            for (const [label, inner] of Object.entries(val)) {
                rows.push({ section: key, label: label, value: _valueText(inner) });
            }
        } else {
            rows.push({ section: null, label: key, value: _valueText(val) });
        }
    }
    return rows;
}

function _panel() { return document.getElementById("properties-panel"); }
function _content() { return document.getElementById("properties-content"); }

export const PropertiesPanel = {
    show(properties) {
        const rows = propertyRows(properties);
        if (!rows.length) { this.clear(); return; }
        const content = _content();
        content.textContent = "";
        let current = null;
        for (const r of rows) {
            if (r.section !== null && r.section !== current) {
                const title = document.createElement("div");
                title.className = "properties-section";
                title.textContent = r.section;
                content.appendChild(title);
            }
            current = r.section;
            const row = document.createElement("div");
            row.className = "info-row";
            const label = document.createElement("span");
            label.className = "info-label";
            label.textContent = r.label + ": ";
            const value = document.createElement("span");
            value.className = "properties-value";
            value.textContent = r.value;
            row.appendChild(label);
            row.appendChild(value);
            content.appendChild(row);
        }
        _panel().hidden = false;
    },

    clear() {
        const content = _content();
        if (content) content.textContent = "";
        const panel = _panel();
        if (panel) panel.hidden = true;
    },
};
