/**
 * Zarr chunk decoding: the compressors of ZarrVolume.js's `compressor` (gzip, blosc, zstd) over plain
 * bytes. No DOM, no network. gzip goes through the browser's DecompressionStream; zstd is the caller's
 * function (the vendored fzstd `decompress`); blosc is read here, as a Blosc 1 frame of byte-shuffled or
 * unshuffled LZ4 or zstd blocks.
 *
 * Blosc 1 frame: a 16-byte header (version, compressor version, flags, typesize, then nbytes, blocksize
 * and cbytes as little-endian uint32), one int32 offset per block (from the frame's start), then the
 * blocks. Flags: 0x1 byte shuffle, 0x2 the payload is the data as it is, 0x4 bit shuffle (refused), 0x10
 * blocks are not split into streams; the compressor is `flags >> 5` (1 LZ4 and LZ4 HC, 3 zlib (refused),
 * 4 zstd).
 */

const HEADER = 16;
const MEMCPYED = 0x2;
const BYTE_SHUFFLE = 0x1;
const BIT_SHUFFLE = 0x4;
const DONT_SPLIT = 0x10;
const COMPRESSOR_NAMES = ['blosclz', 'lz4', 'snappy', 'zlib', 'zstd'];
/** A block is split into one stream per byte of the type when its streams are at least this long. */
const MIN_STREAM = 128;
/** The widest type whose blocks are split into streams. */
const MAX_SPLITS = 16;

const corrupt = () => new Error('lz4 block is corrupt');

/**
 * Decode one LZ4 block (no frame, no header) into `out`.
 * @param {Uint8Array} src - the compressed block
 * @param {Uint8Array} out - the buffer for the decoded bytes
 * @returns {number} the bytes written
 * @throws {Error} 'lz4 block is corrupt' when the block runs past its input or past `out`, or has a bad offset
 */
export function lz4Block(src, out) {
    const n = src.length;
    const cap = out.length;
    let s = 0;
    let o = 0;
    while (s < n) {
        const token = src[s++];
        let literals = token >> 4;
        if (literals === 15) {
            let b;
            do {
                if (s >= n) throw corrupt();
                b = src[s++];
                literals += b;
            } while (b === 255);
        }
        if (s + literals > n || o + literals > cap) throw corrupt();
        out.set(src.subarray(s, s + literals), o);
        s += literals;
        o += literals;
        if (s >= n) break;   // the last sequence has literals only
        if (s + 2 > n) throw corrupt();
        const offset = src[s] | (src[s + 1] << 8);
        s += 2;
        if (offset === 0 || offset > o) throw corrupt();
        let length = token & 15;
        if (length === 15) {
            let b;
            do {
                if (s >= n) throw corrupt();
                b = src[s++];
                length += b;
            } while (b === 255);
        }
        length += 4;
        if (o + length > cap) throw corrupt();
        if (offset >= length) {
            out.copyWithin(o, o - offset, o - offset + length);
            o += length;
        } else {
            for (let i = 0; i < length; i++, o++) out[o] = out[o - offset];   // overlapping: byte by byte
        }
    }
    return o;
}

/** Undo the byte shuffle of one block: `tmp` holds the type's byte 0 of every value, then byte 1, and so on. */
function unshuffle(tmp, dest, at, typesize) {
    const size = tmp.length;
    const values = Math.floor(size / typesize);
    for (let j = 0; j < typesize; j++) {
        for (let i = 0; i < values; i++) dest[at + i * typesize + j] = tmp[j * values + i];
    }
    const whole = values * typesize;
    for (let i = whole; i < size; i++) dest[at + i] = tmp[i];   // the bytes after the last whole value
}

/**
 * Decode a Blosc 1 frame.
 * @param {Uint8Array} frame
 * @param {(b: Uint8Array) => Uint8Array} zstd - decompresses one zstd frame
 * @returns {Uint8Array} the data
 * @throws {Error} 'unsupported blosc frame: <what>': 'truncated', 'bit shuffle', 'zlib' or another compressor
 */
export function bloscDecode(frame, zstd) {
    const fail = what => new Error(`unsupported blosc frame: ${what}`);
    if (frame.length < HEADER) throw fail('truncated');
    const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
    const flags = frame[2];
    const typesize = frame[3] || 1;
    const nbytes = view.getUint32(4, true);
    const blocksize = view.getUint32(8, true);
    const cbytes = view.getUint32(12, true);
    if (frame.length < cbytes) throw fail('truncated');
    const out = new Uint8Array(nbytes);
    if (nbytes === 0) return out;
    if (flags & MEMCPYED) {
        if (frame.length < HEADER + nbytes) throw fail('truncated');
        out.set(frame.subarray(HEADER, HEADER + nbytes));
        return out;
    }
    if (flags & BIT_SHUFFLE) throw fail('bit shuffle');
    const code = flags >> 5;
    if (code !== 1 && code !== 4) throw fail(COMPRESSOR_NAMES[code] ?? `compressor ${code}`);
    if (blocksize === 0) throw fail('truncated');
    const shuffled = (flags & BYTE_SHUFFLE) !== 0 && typesize > 1;
    const nblocks = Math.ceil(nbytes / blocksize);
    if (frame.length < HEADER + 4 * nblocks) throw fail('truncated');
    for (let b = 0; b < nblocks; b++) {
        const start = view.getInt32(HEADER + 4 * b, true);
        const at = b * blocksize;
        const size = Math.min(blocksize, nbytes - at);
        const split = !(flags & DONT_SPLIT) && size === blocksize && typesize <= MAX_SPLITS && Math.floor(blocksize / typesize) >= MIN_STREAM;
        const streams = split ? typesize : 1;
        const streamSize = Math.floor(size / streams);
        const target = shuffled ? new Uint8Array(size) : out.subarray(at, at + size);
        let pos = start;
        for (let k = 0; k < streams; k++) {
            if (start < HEADER || pos + 4 > frame.length) throw fail('truncated');
            const length = view.getInt32(pos, true);
            pos += 4;
            if (length < 0 || pos + length > frame.length) throw fail('truncated');
            const piece = frame.subarray(pos, pos + length);
            const into = target.subarray(k * streamSize, (k + 1) * streamSize);
            if (length === streamSize) {
                into.set(piece);   // stored as it is
            } else if (code === 1) {
                if (lz4Block(piece, into) !== streamSize) throw fail('truncated');
            } else {
                const bytes = zstd(piece);
                if (bytes.length !== streamSize) throw fail('truncated');
                into.set(bytes);
            }
            pos += length;
        }
        if (shuffled) unshuffle(target, out, at, typesize);
    }
    return out;
}

/** Gunzip bytes through the browser's DecompressionStream. */
async function gunzip(bytes) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
}

/**
 * A stored chunk's bytes after its compressor.
 * @param {Uint8Array} bytes
 * @param {null|'gzip'|'blosc'|'zstd'} compressor
 * @param {(b: Uint8Array) => Uint8Array} zstd - decompresses one zstd frame (fzstd's `decompress`)
 * @returns {Promise<Uint8Array>}
 */
export async function decodeBytes(bytes, compressor, zstd) {
    if (compressor === 'gzip') return gunzip(bytes);
    if (compressor === 'blosc') return bloscDecode(bytes, zstd);
    if (compressor === 'zstd') return zstd(bytes);
    return bytes;
}
