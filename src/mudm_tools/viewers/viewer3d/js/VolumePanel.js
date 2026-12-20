/**
 * Volume panel — rendering mode, raster zoom, ramp low and high, opacity, then the channel rows,
 * wired to a VolumeSet. The container is the sidebar's "Volume" section (a details element):
 * show() gives it its summary and body; hidden until a dataset with a volume is shown.
 *
 * The rows are grouped per volume in a folding group (a details element) with the volume's title
 * as its summary, open while one of its channels shows, then one row per channel of that volume,
 * as the 2D viewer's channel rows: a checkbox shows the channel (at most the set's maxSlots
 * channels in the whole scene at a time; one more is refused, snaps back unchecked and the panel
 * says why), a colour swatch opens the colours to choose from (the palette, or any other), the name,
 * and an opacity slider.
 * Mode, ramp and opacity are set once, for every volume; so is the raster zoom, a check control
 * that shows another level of the pyramid (the finest that fits the GPU is chosen at load). A load
 * error (showError) goes in the same note line the refusal uses; with no volume loaded the panel
 * shows only its heading and the note.
 */
import { PALETTE } from './VolumeLayer.js';
import { closeColorPicker, toggleColorPicker } from './ColorPicker.js';

const MODE_OPTIONS = [['mip', 'Maximum intensity'], ['ramp', 'Ramp']];

// The note's style, for the refusal and for a load error (no display rule, so `hidden` still hides it).
const NOTE_STYLE = 'color:#f0b070;margin:4px 0';

// A channel row's fixed markup; the channel's name goes in through textContent.
const CHANNEL_ROW =
    '<input type="checkbox" style="margin:0;accent-color:#6fdfaf">' +
    '<span class="swatch" title="Click to choose the colour" style="flex:none;display:inline-block;' +
    'width:12px;height:12px;border-radius:2px;cursor:pointer;border:1px solid rgba(255,255,255,0.6)"></span>' +
    '<span class="label" style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></span>' +
    '<input type="range" min="0" max="100" step="1" title="Opacity" style="accent-color:#6fdfaf">';

/** `#rrggbb` of a 0..1 RGB tint, and back. */
function hexOf(tint) {
    return '#' + tint.map(v => Math.round(Math.min(1, Math.max(0, v)) * 255).toString(16).padStart(2, '0')).join('');
}
function tintOf(hex) {
    return [1, 3, 5].map(k => parseInt(hex.substr(k, 2), 16) / 255);
}

/** CSS colour of a 0..1 RGB tint. */
function cssColor([r, g, b]) {
    return `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
}

export class VolumePanel {
    /**
     * @param {HTMLElement} container - the #volume-panel element
     * @param {import('./VolumeSet.js').VolumeSet} set - the dataset's volumes
     * @param {function(): void} requestRender - repaint request (the viewer renders on demand)
     */
    constructor(container, set, requestRender) {
        this.container = container;
        this.set = set;
        this.requestRender = requestRender;
        this.hide();
    }

    /**
     * Build the controls for the loaded volumes and show the panel. The controls start from the
     * current state: mode, raster zoom, ramp and opacity from the set, then per volume (the set's
     * order) a folding group with its title and its channels' rows (asset order), open while a
     * channel of it shows. A load error given before (showError) shows in the note; with no volume
     * loaded only the heading and the note show.
     */
    show() {
        closeColorPicker();   // its swatch goes with the rows
        this.container.replaceChildren();
        const heading = document.createElement('summary');
        heading.textContent = 'Volume';
        this.container.appendChild(heading);
        this._body = document.createElement('div');
        this._body.className = 'volume-body';
        this.container.appendChild(this._body);
        // The error, when showError gave one; else hidden until a checkbox is refused because the
        // scene already shows the set's maxSlots channels.
        this._note = document.createElement('div');
        this._note.className = 'volume-note';
        this._note.style.cssText = NOTE_STYLE;
        this._note.textContent = this._error ?? this._refusal();
        this._note.hidden = !this._error;
        this._body.appendChild(this._note);

        const layers = this.set.layers;
        if (layers.length === 0) {   // nothing to control: the heading and the note
            this.container.hidden = false;
            return;
        }

        const mode = this._select('Mode', MODE_OPTIONS, this.set.mode);
        mode.addEventListener('change', () => {
            this.set.setMode(mode.value);
            this.requestRender();
        });

        const zoom = this._levelSlider('Raster zoom', this.set.zoom, this.set.maxZoom);
        zoom.addEventListener('input', () => {
            this.set.setZoom(parseInt(zoom.value, 10));
            this.requestRender();
        });

        const [lo, hi] = this.set.ramp;
        const rampLow = this._slider('Ramp low', lo);
        const rampHigh = this._slider('Ramp high', hi);
        const onRamp = () => {
            this.set.setRamp(rampLow.value / 100, rampHigh.value / 100);
            this.requestRender();
        };
        rampLow.addEventListener('input', onRamp);
        rampHigh.addEventListener('input', onRamp);

        const opacity = this._slider('Opacity', this.set.opacity);
        opacity.addEventListener('input', () => {
            this.set.setOpacity(opacity.value / 100);
            this.requestRender();
        });

        for (const { title, layer } of layers) {
            const group = document.createElement('details');
            group.className = 'volume-group';
            group.open = layer.channels.some(c => c.visible);
            const header = document.createElement('summary');
            header.className = 'volume-layer-title';
            header.textContent = title;
            header.title = title;
            group.appendChild(header);
            for (const channel of layer.channels) group.appendChild(this._channelRow(layer, channel));
            this._body.appendChild(group);
        }

        this.container.hidden = false;
    }

    /**
     * Show a load error in the note line (text only); kept for the next show() until hide().
     * @param {string} message
     */
    showError(message) {
        this._error = message;
        if (!this._note) return;
        this._note.textContent = message;
        this._note.hidden = false;
    }

    /** Hide the panel and forget its controls and any error. */
    hide() {
        closeColorPicker();
        this._error = null;
        this.container.hidden = true;
        this.container.replaceChildren();
    }

    // --- Internals (text goes in through textContent only: titles, channel names and errors come from files) ---

    /** The note's text when a checkbox is refused. */
    _refusal() {
        return `At most ${this.set.maxSlots} channels show at a time; switch one off first.`;
    }

    /**
     * One channel's row (returned, for its volume's group): checkbox, colour swatch (click: the
     * colours to choose from), name and opacity slider. A checkbox stays disabled while its
     * channel's zoom 0 loads (first enable only).
     * @param {import('./VolumeLayer.js').VolumeLayer} layer - the volume the channel belongs to
     * @param {{name: string, visible: boolean, tint: number[], opacity: number}} channel
     */
    _channelRow(layer, channel) {
        const row = document.createElement('div');
        row.className = 'volume-channel';
        row.innerHTML = CHANNEL_ROW;   // fixed markup, no file text
        const [on, swatch, name, opacity] = row.children;
        row.title = channel.name;   // the full name on hover anywhere in the row (the name itself may be cut)
        on.checked = channel.visible;
        on.title = `Show this channel (at most ${this.set.maxSlots} channels in the scene at a time)`;
        let tint = channel.tint;
        swatch.style.background = cssColor(tint);
        name.textContent = channel.name;
        name.title = channel.name;
        opacity.value = String(Math.round(channel.opacity * 100));

        on.addEventListener('change', () => {
            this._note.hidden = true;
            if (!on.checked) {
                this.set.setChannelVisible(layer, channel.name, false);
                this.requestRender();
                return;
            }
            on.disabled = true;
            this.set.setChannelVisible(layer, channel.name, true).then(
                shown => {   // false: refused (one too many in the scene) or stale
                    on.checked = shown;
                    if (!shown && this.set.slots.length >= this.set.maxSlots) {
                        this._note.textContent = this._refusal();
                        this._note.hidden = false;
                    }
                },
                err => {
                    on.checked = false;
                    console.error('[VolumePanel] channel load failed:', err);
                },
            ).finally(() => {
                on.disabled = false;
                this.requestRender();
            });
        });
        swatch.addEventListener('click', () => {
            toggleColorPicker(swatch, PALETTE.map(hexOf), hexOf(tint), color => {
                tint = tintOf(color);
                swatch.style.background = cssColor(tint);
                layer.setChannelTint(channel.name, tint);
                this.requestRender();
            });
        });
        opacity.addEventListener('input', () => {
            layer.setChannelOpacity(channel.name, opacity.value / 100);
            this.requestRender();
        });
        return row;
    }

    _row(labelText) {
        const row = document.createElement('div');
        row.className = 'volume-row';
        const label = document.createElement('span');
        label.className = 'label';
        label.textContent = labelText;
        row.appendChild(label);
        this._body.appendChild(row);
        return row;
    }

    _select(labelText, options, value) {
        const row = this._row(labelText);
        const select = document.createElement('select');
        for (const [optionValue, text] of options) {
            const option = document.createElement('option');
            option.value = optionValue;
            option.textContent = text;
            select.appendChild(option);
        }
        if (value != null) select.value = value;
        row.appendChild(select);
        return select;
    }

    /** A 0..max integer range input with a "value / max" readout, for the pyramid level shown. */
    _levelSlider(labelText, value, max) {
        const row = this._row(labelText);
        const input = document.createElement('input');
        input.type = 'range';
        input.min = '0';
        input.max = String(max);
        input.step = '1';
        input.value = String(value);
        input.title = 'The pyramid level shown: the finest that fits the GPU is chosen at load; coarser levels for checks';
        const readout = document.createElement('span');
        readout.className = 'val';
        readout.textContent = `${input.value} / ${max}`;
        input.addEventListener('input', () => { readout.textContent = `${input.value} / ${max}`; });
        row.appendChild(input);
        row.appendChild(readout);
        return input;
    }

    /** A 0..100 % range input standing for a 0..1 fraction. */
    _slider(labelText, fraction) {
        const row = this._row(labelText);
        const input = document.createElement('input');
        input.type = 'range';
        input.min = '0';
        input.max = '100';
        input.step = '1';
        input.value = String(Math.round(fraction * 100));
        const readout = document.createElement('span');
        readout.className = 'val';
        readout.textContent = `${input.value}%`;
        input.addEventListener('input', () => { readout.textContent = `${input.value}%`; });
        row.appendChild(input);
        row.appendChild(readout);
        return input;
    }
}
