// viewer2d/js/LayerPanel.js

import { searchSelect } from "./SearchSelect.js";

// A row is the whole layer (its outlines, fills and points), so it is named by what the layer holds.
const LAYER_LABELS = {
    cells: "Cells",
    nuclei: "Nuclei",
    transcripts: "Transcripts",
};

// The image toggle's label. It switches every channel, so with several it names the group; with one it is
// the image's own label, else the platform's usual image.
export function _rasterLabel(m){
    const channels = Math.max(((m && m.rasters) || []).length, ((m && m.store_rasters) || []).length);
    if (channels > 1) return 'Image channels';
    if (m && m.raster && m.raster.label) return m.raster.label;
    const p = (m && m.platform) || '';
    return ({cosmx:'Morphology (IF composite)', visium:'H&E', 'visium-hd':'H&E',
             mibi:'Nuclear stain (H3)', merscope:'DAPI', codex:'Nuclear stain', xenium:'DAPI'})[p] || 'Image';
}

export const LayerPanel = {
    // `options.filters` false: the page has its own name filter and legend (the deck.gl page's sections), so
    // this panel leaves `#gene-filter` and `#color-legend` alone.
    init(metadata, rasterLayer, vectorGridLayer, hiddenLayers, datasetId, pointSize = null, options = {}) {
        const _fl = (metadata.vectors && metadata.vectors.feature_label) || "Gene";
        window._featureLabel = _fl;
        window._featureLabelPlural = (metadata.vectors && metadata.vectors.feature_label_plural) || (_fl.toLowerCase()+"s");
        const _ftitle = document.getElementById("gene-filter-title"); if (_ftitle) _ftitle.textContent = _fl + " Filter";
        const container = document.getElementById("layer-toggles");
        container.innerHTML = "";

        // Zoom readout — current tile zoom / max. main.js's _updateZoomUI() refreshes this on zoomend and
        // once per dataset load; the per-layer badges below carry data-min-zoom so it can grey the ones
        // not yet rendered at the current zoom.
        const zr = document.createElement("div");
        zr.id = "zoom-readout";
        zr.style.cssText = "font-size:0.72rem;color:#a0aec0;margin-bottom:6px;padding-bottom:6px;" +
            "border-bottom:1px solid #2d3748;";
        zr.textContent = "Zoom –";
        container.appendChild(zr);

        // Raster toggle. A dataset without an image (no tile pyramid and no store) passes no raster layer (null)
        // and gets no toggle.
        if (rasterLayer) this._addToggle(container, _rasterLabel(metadata), "#888888", true, (checked) => {
            if (checked) rasterLayer.setOpacity(1);
            else rasterLayer.setOpacity(0);
        }).classList.add("raster-toggle");

        // Vector layer toggles. A raster-only dataset passes no grid (null); a placeholder layer
        // (min_zoom > max_zoom) can never show, so it gets no toggle. Each row names its layer id
        // (data-layer), for what a page puts beside it.
        metadata.vectors.layers.forEach((layerDef) => {
            if (layerDef.min_zoom > layerDef.max_zoom) return;
            const row = this._addToggle(
                container,
                LAYER_LABELS[layerDef.id] || layerDef.id,
                layerDef.color,
                !hiddenLayers.has(layerDef.id),   // a very dense point layer starts unticked (main.js)
                (checked) => {
                    if (checked) {
                        hiddenLayers.delete(layerDef.id);
                    } else {
                        hiddenLayers.add(layerDef.id);
                    }
                    if (vectorGridLayer && vectorGridLayer.restyleAll) vectorGridLayer.restyleAll();
                },
                layerDef.type === "point" ? "circle" : "square",
                layerDef.min_zoom || 0
            );
            row.dataset.layer = layerDef.id;
        });

        // Point size: one slider for every point layer, only when the dataset has a point layer that can show.
        const hasPoints = metadata.vectors.layers.some((layerDef) =>
            layerDef.type === "point" && !(layerDef.min_zoom > layerDef.max_zoom));
        if (pointSize && vectorGridLayer && hasPoints) {
            const row = document.createElement("label");
            row.className = "point-size";
            row.appendChild(document.createTextNode("Point size"));
            const slider = document.createElement("input");
            slider.id = "point-radius";
            slider.type = "range";
            slider.min = String(pointSize.min); slider.max = String(pointSize.max);
            slider.step = String(pointSize.step); slider.value = String(pointSize.value);
            const shown = document.createElement("span");
            shown.className = "point-size-value";
            shown.textContent = pointSize.value + " px";
            slider.addEventListener("input", () => { shown.textContent = pointSize.onChange(slider.value) + " px"; });
            row.appendChild(slider);
            row.appendChild(shown);
            container.appendChild(row);
        }

        if (options.filters === false) return;

        // Gene filter — load from sidecar or collect from hover events
        this._setupGeneFilter(vectorGridLayer, datasetId);

        // Color legend from colormap
        this._loadColorLegend(datasetId, vectorGridLayer);
    },

    _addToggle(container, label, color, checked, onChange, shape = "square", minZoom = null) {
        const wrapper = document.createElement("label");
        wrapper.className = "layer-toggle";
        wrapper.style.setProperty("--layer-color", color);

        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.checked = checked;
        checkbox.addEventListener("change", () => onChange(checkbox.checked));

        const swatch = document.createElement("span");
        swatch.className = "layer-swatch";
        swatch.style.background = color;
        if (shape === "circle") swatch.style.borderRadius = "50%";

        const text = document.createTextNode(label);

        wrapper.appendChild(checkbox);
        wrapper.appendChild(swatch);
        wrapper.appendChild(text);

        // Per-layer presence badge ("z6+") pushed to the right edge; greyed by _updateZoomUI when the
        // current zoom is below this floor (i.e. the layer isn't rendered yet). null => no badge (raster).
        if (minZoom !== null && minZoom !== undefined) {
            const badge = document.createElement("span");
            badge.className = "layer-badge";
            badge.dataset.minZoom = String(minZoom);
            badge.textContent = "z" + minZoom + "+";
            badge.title = "Rendered from zoom " + minZoom;
            badge.style.cssText = "margin-left:auto;font-size:0.66rem;color:#63b3ed;" +
                "border:1px solid #2d3748;border-radius:3px;padding:0 4px;white-space:nowrap;";
            wrapper.appendChild(badge);
        }

        container.appendChild(wrapper);
        return wrapper;
    },

    // A line about the image under its toggle, e.g. why a store cannot be drawn. The toggles are rebuilt for
    // every dataset, so the line goes with the next one; the same line is not shown twice.
    rasterNote(text) {
        const container = document.getElementById("layer-toggles");
        if (!container || !text) return;
        if ([...container.querySelectorAll(".raster-note")].some((el) => el.textContent === text)) return;
        const note = document.createElement("div");
        note.className = "raster-note";
        note.textContent = text;  // a message from the network and the descriptor: never as HTML
        const notes = container.querySelectorAll(".raster-toggle, .raster-carrier, .raster-note");
        const after = notes.length ? notes[notes.length - 1] : container.firstChild;  // else under the zoom readout
        container.insertBefore(note, after ? after.nextSibling : null);
    },

    // Under the image toggle, for a dataset that lists its image as tile pyramids and as an OME-Zarr store:
    // `Pixels:` with `rendered` (the tiles) and `stored values` (the store), the carrier drawn marked. A click
    // calls onPick("tiles" or "store"). One carrier, or none: no switch. Rebuilt with the panel for every dataset.
    carrierSwitch(carriers, active, onPick) {
        const container = document.getElementById("layer-toggles");
        if (!container || !Array.isArray(carriers) || carriers.length !== 2) return;
        const row = document.createElement("div");
        row.className = "raster-carrier";
        row.appendChild(document.createTextNode("Pixels:"));
        [["tiles", "rendered"], ["store", "stored values"]].forEach(([kind, label]) => {
            const button = document.createElement("button");
            button.type = "button";
            button.dataset.carrier = kind;
            button.textContent = label;
            button.setAttribute("aria-pressed", String(kind === active));
            button.addEventListener("click", () => onPick(kind));
            row.appendChild(button);
        });
        const toggle = container.querySelector(".raster-toggle");
        container.insertBefore(row, toggle ? toggle.nextSibling : null);
    },

    // Marks the carrier drawn on the switch (aria-pressed); without a switch it does nothing.
    markCarrier(kind) {
        document.querySelectorAll("#layer-toggles .raster-carrier button").forEach((button) => {
            button.setAttribute("aria-pressed", String(button.dataset.carrier === kind));
        });
    },

    async _setupGeneFilter(vectorGridLayer, datasetId) {
        const select = document.getElementById("gene-filter");
        // A gene panel can hold thousands of names: the page shows a search box, and the select behind it
        // stays what the rest of the page reads and listens to.
        const box = searchSelect(select);
        box.setHidden(!vectorGridLayer);  // a raster-only dataset has nothing to filter; the panel is rebuilt for every dataset
        if (!vectorGridLayer) return;

        // Try to load gene list from sidecar file
        try {
            const resp = await fetch(`/tiles2d/${datasetId}/gene_list.json`);
            if (resp.ok) {
                const genes = await resp.json();
                select.innerHTML = ('<option value="">All ' + (window._featureLabelPlural || "genes") + '</option>');
                genes.forEach((g) => {
                    const opt = document.createElement("option");
                    opt.value = g;
                    opt.textContent = g;
                    select.appendChild(opt);
                });
            }
        } catch (_) {
            // Fallback: collect from hover events
            const genes = new Set();
            vectorGridLayer.on("mouseover", (e) => {
                const name = e.layer.properties && e.layer.properties.gene_name;
                if (name && !genes.has(name)) {
                    genes.add(name);
                    const current = select.value;
                    select.innerHTML = ('<option value="">All ' + (window._featureLabelPlural || "genes") + '</option>');
                    [...genes].sort().forEach((g) => {
                        const opt = document.createElement("option");
                        opt.value = g;
                        opt.textContent = g;
                        select.appendChild(opt);
                    });
                    select.value = current;
                    box.refresh();
                }
            });
        }
        box.refresh();  // the options are another dataset's now

        select.addEventListener("change", () => {
            if (vectorGridLayer && vectorGridLayer.restyleAll) vectorGridLayer.restyleAll();
        });
    },

    async _loadColorLegend(datasetId, vectorGridLayer) {
        const container = document.getElementById("color-legend");
        container.innerHTML = "";
        try {
            const resp = await fetch(`/tiles2d/${datasetId}/gene_colormap.json`);
            if (!resp.ok) return;
            const cm = await resp.json();

            const hiddenCategories = new Set();
            const checkboxes = [];

            // Debounced redraw — batches rapid checkbox changes
            let redrawTimer = null;
            const scheduleRedraw = () => {
                if (redrawTimer) clearTimeout(redrawTimer);
                redrawTimer = setTimeout(() => {
                    if (vectorGridLayer && vectorGridLayer.restyleAll) vectorGridLayer.restyleAll();
                }, 150);
            };

            // Toggle all button
            const toggleRow = document.createElement("div");
            toggleRow.style.cssText = "display:flex;gap:6px;margin-bottom:6px;";
            const toggleBtn = document.createElement("button");
            toggleBtn.textContent = "Toggle all";
            toggleBtn.style.cssText = "background:#2d3748;color:#e2e8f0;border:1px solid #4a5568;border-radius:3px;padding:2px 8px;font-size:0.7rem;cursor:pointer;";
            let allChecked = true;
            toggleBtn.addEventListener("click", () => {
                allChecked = !allChecked;
                checkboxes.forEach(({ cb, catName }) => {
                    cb.checked = allChecked;
                    if (allChecked) {
                        hiddenCategories.delete(catName);
                    } else {
                        hiddenCategories.add(catName);
                    }
                });
                window._hiddenGeneCategories = hiddenCategories;
                scheduleRedraw();
            });
            toggleRow.appendChild(toggleBtn);
            container.appendChild(toggleRow);

            const entries = [...Object.entries(cm.categories),
                             ["Other", { color: cm.default_color || "#888888", genes: [] }]];

            const _seenCats = new Set();
            for (const [catName, catDef] of entries) {
                if (_seenCats.has(catName)) continue; _seenCats.add(catName);
                const item = document.createElement("label");
                item.style.cssText = "display:flex;align-items:center;gap:6px;margin-bottom:4px;cursor:pointer;font-size:0.8rem;";

                const cb = document.createElement("input");
                cb.type = "checkbox";
                cb.checked = true;
                cb.style.accentColor = catDef.color;

                const swatch = document.createElement("span");
                swatch.style.cssText = `display:inline-block;width:10px;height:10px;border-radius:50%;background-color:${catDef.color};flex-shrink:0;`;

                const label = document.createTextNode(catName);

                cb.addEventListener("change", () => {
                    if (cb.checked) {
                        hiddenCategories.delete(catName);
                    } else {
                        hiddenCategories.add(catName);
                    }
                    window._hiddenGeneCategories = hiddenCategories;
                    scheduleRedraw();
                });

                checkboxes.push({ cb, catName });
                item.appendChild(cb);
                item.appendChild(swatch);
                item.appendChild(label);
                container.appendChild(item);
            }

            // Build gene → category lookup
            const geneToCat = {};
            for (const [catName, catDef] of Object.entries(cm.categories)) {
                for (const gene of catDef.genes) {
                    geneToCat[gene] = catName;
                }
            }
            window._geneCategoryMap = geneToCat;
            window._hiddenGeneCategories = hiddenCategories;

        } catch (_) {}
    },
};
