// viewer2d/js/deck/mvtKeys.mjs
//
// The property names each layer of a Mapbox Vector Tile defines, read from the tile's bytes without decoding
// its features.
//
// Why: deck.gl's binary tile format keeps numeric properties in one column per name for the whole tile, filled
// with zero where a feature has no such property. A feature of one layer then seems to carry the numeric
// properties of every other layer, as 0. A layer's own key list says which of them are real.
//
// Tile  { repeated Layer layers = 3; }
// Layer { string name = 1; repeated Feature features = 2; repeated string keys = 3; repeated Value values = 4; ... }

const _text = new TextDecoder();

// A varint at `pos`: [value, next position]. Values here are tags and lengths, well inside 2^53.
function _varint(bytes, pos) {
    let value = 0, scale = 1;
    for (;;) {
        if (pos >= bytes.length) throw new RangeError('truncated tile');
        const b = bytes[pos++];
        value += (b & 0x7f) * scale;
        if (b < 0x80) return [value, pos];
        scale *= 128;
    }
}

// The fields of the message in bytes[start, end): calls visit(field, wireType, valueStart, valueEnd) for the
// length-delimited ones and skips the rest.
function _fields(bytes, start, end, visit) {
    let pos = start;
    while (pos < end) {
        let tag;
        [tag, pos] = _varint(bytes, pos);
        const field = Math.floor(tag / 8), wire = tag % 8;
        if (wire === 0) { [, pos] = _varint(bytes, pos); }
        else if (wire === 1) { pos += 8; }
        else if (wire === 5) { pos += 4; }
        else if (wire === 2) {
            let length;
            [length, pos] = _varint(bytes, pos);
            if (pos + length > end) throw new RangeError('truncated tile');
            visit(field, pos, pos + length);
            pos += length;
        } else {
            throw new RangeError('not a vector tile');
        }
    }
}

/**
 * Layer name -> the set of property names its features use. An empty map for bytes that are not a tile.
 * @param {ArrayBuffer|Uint8Array} data
 * @returns {Map<string, Set<string>>}
 */
export function layerKeys(data) {
    const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
    const out = new Map();
    try {
        _fields(bytes, 0, bytes.length, (field, start, end) => {
            if (field !== 3) return;
            let name = '';
            const keys = new Set();
            _fields(bytes, start, end, (f, s, e) => {
                if (f === 1) name = _text.decode(bytes.subarray(s, e));
                else if (f === 3) keys.add(_text.decode(bytes.subarray(s, e)));
            });
            const seen = out.get(name);
            if (seen) keys.forEach((k) => seen.add(k)); else out.set(name, keys);
        });
    } catch (e) {
        return new Map();
    }
    return out;
}

/**
 * A feature's properties without the numeric ones its layer does not define. `keys` is the layer's key set;
 * without one (an unknown layer) the properties are returned as they are. `keep` names are never dropped.
 */
export function ownProperties(properties, keys, keep = []) {
    if (!keys) return properties;
    const out = {};
    for (const k of Object.keys(properties)) {
        if (typeof properties[k] === 'number' && !keys.has(k) && !keep.includes(k)) continue;
        out[k] = properties[k];
    }
    return out;
}
