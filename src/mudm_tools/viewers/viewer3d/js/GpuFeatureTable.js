// Feature table: numbers every dataset feature and packs its colour and highlight state into one
// 32-bit word for a GPU buffer. Pure logic, no imports.
//
// state word: r | g << 8 | b << 16 | flags << 24 (sRGB bytes, stored unsigned).

export const NO_FEATURE = 0xFFFFFFFF;
export const HIGHLIGHT_BIT = 0x01000000;
export const DEFAULT_COLOR = '#cccccc';
export const NO_VALUE_COLOR = '#555555';

const _byte = (v) => Math.max(0, Math.min(255, Math.round(v)));

/** Parse '#rgb', '#rrggbb', 'rgb(r, g, b)' or 'hsl(h, s%, l%)' into [r, g, b] bytes; null if not understood. */
export function parseColor(str) {
    if (typeof str !== 'string') return null;
    const s = str.trim();
    let m = /^#([0-9a-f]{3})$/i.exec(s);
    if (m) return [...m[1]].map((c) => parseInt(c + c, 16));
    m = /^#([0-9a-f]{6})$/i.exec(s);
    if (m) return [0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16));
    const num = '(-?\\d+(?:\\.\\d+)?)';
    m = new RegExp(`^rgb\\(\\s*${num}\\s*,\\s*${num}\\s*,\\s*${num}\\s*\\)$`, 'i').exec(s);
    if (m) return [_byte(+m[1]), _byte(+m[2]), _byte(+m[3])];
    m = new RegExp(`^hsl\\(\\s*${num}\\s*,\\s*${num}%\\s*,\\s*${num}%\\s*\\)$`, 'i').exec(s);
    if (m) {
        const h = ((+m[1] % 360) + 360) % 360;
        const sat = Math.max(0, Math.min(1, +m[2] / 100));
        const l = Math.max(0, Math.min(1, +m[3] / 100));
        const c = (1 - Math.abs(2 * l - 1)) * sat;
        const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
        const off = l - c / 2;
        const k = Math.floor(h / 60);
        const rgb = [[c, x, 0], [x, c, 0], [0, c, x], [0, x, c], [x, 0, c], [c, 0, x]][k] || [c, 0, x];
        return rgb.map((v) => _byte((v + off) * 255));
    }
    return null;
}

/** Same rule as TileManager._resolveFeatureName. */
export function resolveFeatureName(props) {
    if (!props) return '';
    const rawName = props.name;
    return (rawName && !/^feature_\d+$/.test(rawName) ? rawName : null)
        || props.acronym || props.instance
        || (props.body_id != null ? String(props.body_id) : '');
}

const _pack = (rgb) => (rgb[0] | (rgb[1] << 8) | (rgb[2] << 16)) >>> 0;

export class GpuFeatureTable {
    constructor(featureIndex) {
        this._index = featureIndex || {};
        this._names = Object.keys(this._index);
        this._ids = new Map(this._names.map((n, i) => [n, i]));
        this.count = this._names.length;
        this.state = new Uint32Array(this.count);
        this.version = 0;
        this._attribute = null;
        this._palette = null;
        this._recolor();
    }

    idOf(name) {
        const id = this._ids.get(name);
        return id === undefined ? NO_FEATURE : id;
    }

    nameOf(id) {
        return id >= 0 && id < this.count ? this._names[id] : null;
    }

    /**
     * Colour rule of TileManager._getFeatureColor; a string parseColor cannot read counts as missing. `parse` reads
     * a colour string as parseColor does (_recolor gives one that parses each distinct string once).
     */
    _colorOf(name, parse = parseColor) {
        const feat = this._index[name];
        if (this._attribute) {
            const val = feat ? this._palette?.get(String(feat[this._attribute] ?? '')) : undefined;
            return parse(val) || parse(NO_VALUE_COLOR);
        }
        return parse(feat?.color) || parse(DEFAULT_COLOR);
    }

    _recolor() {
        // Features share few colour strings (palette entries, the dataset's own colours): parse each once.
        const parsed = new Map();
        const parse = (str) => {
            let rgb = parsed.get(str);
            if (rgb === undefined) {
                rgb = parseColor(str);
                parsed.set(str, rgb);
            }
            return rgb;
        };
        for (let i = 0; i < this.count; i++) {
            const flags = this.state[i] & 0xff000000;
            this.state[i] = (_pack(this._colorOf(this._names[i], parse)) | flags) >>> 0;
        }
    }

    setColorBy(attribute, palette) {
        this._attribute = attribute || null;
        this._palette = this._attribute ? (palette || new Map()) : null;
        this._recolor();
        this.version++;
    }

    setHighlight(name, on) {
        const id = this._ids.get(name);
        if (id === undefined) return;
        const cur = this.state[id];
        const next = (on ? (cur | HIGHLIGHT_BIT) : (cur & ~HIGHLIGHT_BIT)) >>> 0;
        if (next === cur) return;
        this.state[id] = next;
        this.version++;
    }
}
