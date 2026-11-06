/**
 * Volume panel — channel rows, rendering mode, ramp low and high, and opacity controls wired to a
 * VolumeSet. Hidden until a dataset with a volume is shown.
 *
 * The rows are grouped per volume: a header with the volume's title, then one row per channel of
 * that volume, as the 2D viewer's channel rows: a checkbox shows the channel (at most the set's
 * maxSlots channels in the whole scene at a time; one more is refused, snaps back unchecked and the
 * panel says why), a colour swatch cycles the palette on click, the name, and an opacity slider.
 * Mode, ramp and opacity are set once, for every volume. A load error (showError) goes in the same
 * note line the refusal uses; with no volume loaded the panel shows only its heading and the note.
 */
import { PALETTE } from './VolumeLayer.js';

const MODE_OPTIONS = [['mip', 'Maximum intensity'], ['ramp', 'Ramp']];

// A volume's group header style; the title goes in through textContent.
const LAYER_TITLE_STYLE = 'color:#ccc;font-weight:600;margin:8px 0 4px;overflow:hidden;' +
    'text-overflow:ellipsis;white-space:nowrap';

// The note's style, for the refusal and for a load error (no display rule, so `hidden` still hides it).
const NOTE_STYLE = 'color:#f0b070;margin:4px 0';

// A channel row's fixed markup; the channel's name goes in through textContent.
const CHANNEL_ROW =
    '<input type="checkbox" style="margin:0;accent-color:#6fdfaf">' +
    '<span class="swatch" title="Click to change the colour" style="flex:none;display:inline-block;' +
    'width:12px;height:12px;border-radius:2px;cursor:pointer;border:1px solid rgba(255,255,255,0.6)"></span>' +
    '<span class="label" style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></span>' +
    '<input type="range" min="0" max="100" step="1" title="Opacity">';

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
     * current state: per volume (the set's order), its title and its channels' rows (asset order);
     * then mode, ramp and opacity from the set. A load error given before (showError) shows in the
     * note; with no volume loaded only the heading and the note show.
     */
    show() {
        this.container.replaceChildren();
        const heading = document.createElement('h3');
        heading.textContent = 'Volume';
        this.container.appendChild(heading);
        // The error, when showError gave one; else hidden until a checkbox is refused because the
        // scene already shows the set's maxSlots channels.
        this._note = document.createElement('div');
        this._note.className = 'volume-note';
        this._note.style.cssText = NOTE_STYLE;
        this._note.textContent = this._error ?? this._refusal();
        this._note.hidden = !this._error;
        this.container.appendChild(this._note);

        const layers = this.set.layers;
        for (const { title, layer } of layers) {
            const header = document.createElement('div');
            header.className = 'volume-layer-title';
            header.style.cssText = LAYER_TITLE_STYLE;
            header.textContent = title;
            header.title = title;
            this.container.appendChild(header);
            for (const channel of layer.channels) this._channelRow(layer, channel);
        }
        if (layers.length === 0) {   // nothing to control: the heading and the note
            this.container.hidden = false;
            return;
        }

        const mode = this._select('Mode', MODE_OPTIONS, this.set.mode);
        mode.addEventListener('change', () => {
            this.set.setMode(mode.value);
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
     * One channel's row: checkbox, colour swatch (click: the palette's next colour), name and
     * opacity slider. A checkbox stays disabled while its channel's zoom 0 loads (first enable only).
     * @param {import('./VolumeLayer.js').VolumeLayer} layer - the volume the channel belongs to
     * @param {{name: string, visible: boolean, tint: number[], opacity: number}} channel
     */
    _channelRow(layer, channel) {
        const row = document.createElement('div');
        row.className = 'volume-row';
        row.innerHTML = CHANNEL_ROW;   // fixed markup, no file text
        const [on, swatch, name, opacity] = row.children;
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
            const i = PALETTE.findIndex(c => c.every((v, k) => v === tint[k]));   // -1 (not in it) starts over
            tint = PALETTE[(i + 1) % PALETTE.length];
            swatch.style.background = cssColor(tint);
            layer.setChannelTint(channel.name, tint);
            this.requestRender();
        });
        opacity.addEventListener('input', () => {
            layer.setChannelOpacity(channel.name, opacity.value / 100);
            this.requestRender();
        });
        this.container.appendChild(row);
    }

    _row(labelText) {
        const row = document.createElement('div');
        row.className = 'volume-row';
        const label = document.createElement('span');
        label.className = 'label';
        label.textContent = labelText;
        row.appendChild(label);
        this.container.appendChild(row);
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
