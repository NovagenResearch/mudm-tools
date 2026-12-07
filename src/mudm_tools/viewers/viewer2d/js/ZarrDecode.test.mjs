import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { decompress } from './vendor/fzstd.mjs';
import { lz4Block, bloscDecode, decodeBytes } from './ZarrDecode.js';

// The fixture folder (chunk files zarr-python wrote, and the arrays' bytes) comes from the Python test.
const root = process.env.MUDM_ZARR_FIXTURES;
const fixtures = root ? JSON.parse(fs.readFileSync(`${root}/chunks/cases.json`, 'utf8')) : [];
const skip = root ? false : 'MUDM_ZARR_FIXTURES is not set';
const bin = name => new Uint8Array(fs.readFileSync(`${root}/chunks/${name}.bin`));
const raw = name => new Uint8Array(fs.readFileSync(`${root}/chunks/${name}.raw`));
const same = (a, b) => a.length === b.length && Buffer.compare(a, b) === 0;
const text = bytes => String.fromCharCode(...bytes);

test('lz4Block: a literal run, a match, an overlapping match and extended lengths', () => {
  const block = Uint8Array.from([
    0x40, ...Buffer.from('abcd'), 0x04, 0x00,                 // 4 literals, then 4 bytes from 4 back: abcdabcd
    0x1f, ...Buffer.from('x'), 0x01, 0x00, 0x02,              // 1 literal, then 4 + 15 + 2 = 21 bytes from 1 back (overlapping)
    0xf0, 0x05, ...Buffer.from('y'.repeat(20)),               // 15 + 5 = 20 literals, the last sequence
  ]);
  const out = new Uint8Array(8 + 22 + 20);
  assert.equal(lz4Block(block, out), out.length);
  assert.equal(text(out), 'abcdabcd' + 'x'.repeat(22) + 'y'.repeat(20));
});

test('lz4Block: a block that runs past its output or its input is an error, not a silent cut', () => {
  const block = Uint8Array.from([0x40, ...Buffer.from('abcd'), 0x04, 0x00, 0x10, ...Buffer.from('z')]);
  assert.throws(() => lz4Block(block, new Uint8Array(5)), /lz4/);
  assert.throws(() => lz4Block(block.subarray(0, 4), new Uint8Array(16)), /lz4/);
});

for (const c of fixtures.filter(c => c.kind === 'blosc' && c.shuffle !== 'bitshuffle' && c.inner !== 'zlib')) {
  test(`bloscDecode: ${c.name} (${c.inner}, ${c.shuffle}, ${c.dtype} ${c.shape.join('x')})`, { skip }, () => {
    assert.ok(same(bloscDecode(bin(c.name), decompress), raw(c.name)));
  });
}

test('bloscDecode refuses bit shuffle and zlib frames', { skip }, () => {
  assert.throws(() => bloscDecode(bin('grad16-bitshuffle'), decompress), /^Error: unsupported blosc frame: bit shuffle$/);
  assert.throws(() => bloscDecode(bin('grad16-zlib'), decompress), /^Error: unsupported blosc frame: zlib$/);
});

test('bloscDecode: a frame cut short is truncated, also one without its header', { skip }, () => {
  const frame = bin('grad16-zstd');
  assert.throws(() => bloscDecode(frame.subarray(0, frame.length - 10), decompress), /^Error: unsupported blosc frame: truncated$/);
  assert.throws(() => bloscDecode(frame.subarray(0, 12), decompress), /^Error: unsupported blosc frame: truncated$/);
  const stored = bin('noise16-zstd');   // a stored (memcpy) frame, cut inside its payload
  assert.throws(() => bloscDecode(stored.subarray(0, 100), decompress), /^Error: unsupported blosc frame: truncated$/);
});

test('decodeBytes: zstd, three ways', { skip }, async () => {
  for (const name of ['grad16-zstd0', 'grad16-zstd19', 'grad16-zstd3crc']) {
    assert.ok(same(await decodeBytes(bin(name), 'zstd', decompress), raw(name)), name);
  }
});

test('decodeBytes: gzip, blosc and none', { skip }, async () => {
  assert.ok(same(await decodeBytes(bin('grad16-gzip'), 'gzip', decompress), raw('grad16-gzip')));
  assert.ok(same(await decodeBytes(bin('float32-lz4'), 'blosc', decompress), raw('float32-lz4')));
  const bytes = raw('uint8-zstd');
  assert.ok(same(await decodeBytes(bytes, null, decompress), bytes));
});
