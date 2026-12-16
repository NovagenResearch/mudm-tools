/// Binary fragment format for 2D tile assembly.
///
/// Fragment2D binary format (MF2B) — little-endian, ZSTD-compressed stream:
///   [4 bytes] magic: b"MF2B" (b"MF2A" was the layout with a 4-byte
///             feature_id, b"MF2D" the one without attr; a record of either
///             is refused as bad magic, not misread)
///   [8 bytes] feature_id: u64 (`FeatureId`)
///   [4 bytes] tile_z: u32
///   [4 bytes] tile_x: u32
///   [4 bytes] tile_y: u32
///   [4 bytes] attr: u32 (point property code, NO_ATTR = none)
///   [1 byte]  geom_type: u8 (1=Point, 2=LineString, 3=Polygon)
///   [4 bytes] n_vertices: u32
///   [n_vertices * 2 * 4 bytes] xy: f32 pairs (flat x,y,x,y,...)
///   [4 bytes] n_ring_lengths: u32
///   [n_ring_lengths * 4 bytes] ring_lengths: u32
///   [4 bytes] payload_end_magic: b"2END"
///
/// A fragment with int tags (a point of an `add_parquet_points` call with
/// `int_tags`) is written as an MF2I record instead: magic b"MF2I", the same
/// fields as above up to the ring lengths, then its int tags before the end
/// magic:
///   [4 bytes] n_ints: u32 (at least 1)
///   n_ints times: [1 byte] present: u8 (0 or 1), and when 1 [8 bytes] i64
/// The tag names are not in the record: they are kept once per ingest call
/// (`PointRecord::int_names`, streaming2d.rs), in the order of the slots.
/// Every other fragment is written as an MF2B record (the layout without int
/// tags), and a reader takes either by its magic.

use std::io::{self, Read, Write, BufWriter, BufReader};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};

use crate::feature_id::FeatureId;

const MAGIC: &[u8; 4] = b"MF2B";
/// The magic of a record with int tags (see the layout above).
const INT_MAGIC: &[u8; 4] = b"MF2I";
const END_MAGIC: &[u8; 4] = b"2END";

/// `Fragment2D::attr` of a fragment without a point property value: every
/// fragment that is not a point's, and a point whose value is null or missing.
pub const NO_ATTR: u32 = u32::MAX;

/// The integer tags of a point (`add_parquet_points(int_tags=...)`): one slot
/// per tag of the call that ingested it, in the order of the call's list,
/// `None` where the row's value was missing. Empty for every other fragment.
/// Empty is a null pointer, so a fragment without int tags is one pointer
/// larger than one without the field and allocates nothing more; the slots are boxed twice
/// for that (a boxed slice alone is two words).
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct IntTags(Option<Box<Box<[Option<i64>]>>>);

impl IntTags {
    pub fn new(slots: Vec<Option<i64>>) -> Self {
        if slots.is_empty() {
            Self(None)
        } else {
            Self(Some(Box::new(slots.into_boxed_slice())))
        }
    }

    pub fn slots(&self) -> &[Option<i64>] {
        self.0.as_deref().map_or(&[], |s| s)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    /// The heap bytes of the slots: the slice header's box and the slots; 0
    /// when empty.
    fn heap_bytes(&self) -> usize {
        match self.0.as_deref() {
            None => 0,
            Some(s) => {
                std::mem::size_of::<Box<[Option<i64>]>>() + s.len() * std::mem::size_of::<Option<i64>>()
            }
        }
    }
}

/// A single 2D tile fragment — the clipped portion of one feature in one tile.
#[derive(Debug, Clone)]
pub struct Fragment2D {
    pub feature_id: FeatureId,
    pub tile_z: u32,
    pub tile_x: u32,
    pub tile_y: u32,
    /// A point's property value as its index in the dictionary of the ingest
    /// call that assigned the point's id; `NO_ATTR` for none.
    pub attr: u32,
    pub geom_type: u8,
    /// Flat x,y pairs in normalized [0,1]² space.
    pub xy: Vec<f32>,
    /// Ring vertex counts for Polygon; empty for Point/LineString. A boxed
    /// slice, not a `Vec`: its 8 bytes less hold `ints`, so a fragment is no
    /// larger in memory than one without the field.
    pub ring_lengths: Box<[u32]>,
    /// A point's integer tags; empty for every fragment of a call without them.
    pub ints: IntTags,
}

impl Fragment2D {
    /// Estimate the in-memory byte footprint of this fragment. Without int
    /// tags it is the sum of the fixed fields and the two vectors, so the shard and bucket
    /// sizes of a layer without them do not change; so is the struct's size
    /// (`ints` takes the 8 bytes `ring_lengths` gave up as a boxed slice).
    /// With them it adds their heap bytes.
    pub fn estimate_bytes(&self) -> usize {
        // the id + 4×u32 + 1×u8 + 2 Vec headers (the fields' sum without int tags)
        const FIXED: usize = 8 + 4 * 4 + 1 + 2 * 24;
        FIXED + self.xy.len() * 4 + self.ring_lengths.len() * 4 + self.ints.heap_bytes()
    }
}

/// The order of fragments inside a tile, used by every 2D output so that a
/// tile's features come out the same however the fragments were read: feature
/// id, then geometry type, ring lengths and coordinates (length first, then
/// IEEE total order), then the property code, the int tags and the tile key.
/// Inside one tile the tile key is the same for all, and the property code
/// and int tags follow the feature, so the last three only make the order
/// total over every field.
pub(crate) fn frag2d_cmp(a: &Fragment2D, b: &Fragment2D) -> std::cmp::Ordering {
    a.feature_id
        .cmp(&b.feature_id)
        .then_with(|| a.geom_type.cmp(&b.geom_type))
        .then_with(|| a.ring_lengths.cmp(&b.ring_lengths))
        .then_with(|| a.xy.len().cmp(&b.xy.len()))
        .then_with(|| {
            a.xy.iter()
                .zip(b.xy.iter())
                .find_map(|(x, y)| match x.total_cmp(y) {
                    std::cmp::Ordering::Equal => None,
                    o => Some(o),
                })
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .then_with(|| a.attr.cmp(&b.attr))
        .then_with(|| a.ints.cmp(&b.ints))
        .then_with(|| (a.tile_z, a.tile_x, a.tile_y).cmp(&(b.tile_z, b.tile_x, b.tile_y)))
}

/// Append-only fragment writer with f32 + ZSTD compression.
pub struct Fragment2DWriter {
    writer: Option<zstd::stream::write::Encoder<'static, BufWriter<File>>>,
    count: u64,
    /// Sum of `estimate_bytes()` of the fragments written.
    est_bytes: u64,
}

impl Fragment2DWriter {
    pub fn new(path: &Path) -> io::Result<Self> {
        let file = File::create(path)?;
        let buf = BufWriter::with_capacity(1 << 20, file);
        let encoder = zstd::stream::write::Encoder::new(buf, 3)?;
        Ok(Self {
            writer: Some(encoder),
            count: 0,
            est_bytes: 0,
        })
    }

    pub fn write(&mut self, frag: &Fragment2D) -> io::Result<()> {
        let w = self.writer.as_mut()
            .ok_or_else(|| io::Error::new(io::ErrorKind::Other, "Writer already flushed"))?;

        let n_verts = (frag.xy.len() / 2) as u32;
        let ints = frag.ints.slots();

        w.write_all(if ints.is_empty() { MAGIC } else { INT_MAGIC })?;
        w.write_u64::<LittleEndian>(frag.feature_id)?;
        w.write_u32::<LittleEndian>(frag.tile_z)?;
        w.write_u32::<LittleEndian>(frag.tile_x)?;
        w.write_u32::<LittleEndian>(frag.tile_y)?;
        w.write_u32::<LittleEndian>(frag.attr)?;
        w.write_u8(frag.geom_type)?;
        w.write_u32::<LittleEndian>(n_verts)?;

        // XY: n_verts * 2 floats (already f32)
        for &v in &frag.xy {
            w.write_f32::<LittleEndian>(v)?;
        }

        // Ring lengths
        w.write_u32::<LittleEndian>(frag.ring_lengths.len() as u32)?;
        for &rl in &frag.ring_lengths {
            w.write_u32::<LittleEndian>(rl)?;
        }

        // Int tags (MF2I only)
        if !ints.is_empty() {
            w.write_u32::<LittleEndian>(ints.len() as u32)?;
            for slot in ints {
                match slot {
                    Some(v) => {
                        w.write_u8(1)?;
                        w.write_i64::<LittleEndian>(*v)?;
                    }
                    None => w.write_u8(0)?,
                }
            }
        }

        w.write_all(END_MAGIC)?;
        self.count += 1;
        self.est_bytes += frag.estimate_bytes() as u64;
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        if let Some(mut encoder) = self.writer.take() {
            crate::fragment::write_shard_trailer(&mut encoder, self.count)?; // S1
            encoder.finish()?;
        }
        Ok(())
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    /// Sum of `estimate_bytes()` of the fragments written so far: their
    /// resident size once read back.
    pub fn est_bytes(&self) -> u64 {
        self.est_bytes
    }
}

impl Drop for Fragment2DWriter {
    fn drop(&mut self) {
        // M2 (streaming_review.md, mirrored from Fragment3DWriter): do not
        // finalize during a panic-unwind — a cleanly-finished frame would make
        // the truncated shard decode as a silent EOF instead of an error.
        if std::thread::panicking() {
            return;
        }
        if let Some(mut encoder) = self.writer.take() {
            let _ = crate::fragment::write_shard_trailer(&mut encoder, self.count); // S1
            let _ = encoder.finish();
        }
    }
}

/// The path of shard file `id` in a fragment folder: `shard_{:03}.mf2d`. Ids
/// past 999 have more digits, so the names no longer sort in creation order.
pub fn shard_path(dir: &Path, id: usize) -> PathBuf {
    dir.join(format!("shard_{:03}.mf2d", id))
}

/// `e`, a failure to create, write or finish fragment file `path`, with the
/// path in its message (the kind is kept).
fn file_error(path: &Path, e: io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("fragment file {}: {}", path.display(), e))
}

/// A fragment writer over a series of shard files of bounded size: when the
/// file it is writing has passed `limit` bytes of `estimate_bytes()`, the next
/// fragment finishes that file (trailer included) and starts the next one, so
/// a file holds less than the limit plus one fragment, and every file is a
/// complete fragment file on its own. Names come from `counter`, shared by all
/// the writers of a folder (`shard_path`), so they stay unique.
pub struct RotatingFragment2DWriter {
    dir: PathBuf,
    counter: Arc<AtomicUsize>,
    limit: u64,
    /// The file being written; None once a file is finished and no fragment
    /// has come since.
    current: Option<(PathBuf, Fragment2DWriter)>,
    /// The files finished, in order, each with the estimate of what it holds.
    finished: Vec<(PathBuf, u64)>,
    /// Sum of `estimate_bytes()` over every fragment written, in all files.
    est_bytes: u64,
    /// Set by `flush`: the last file is finished and no more are started.
    flushed: bool,
}

impl RotatingFragment2DWriter {
    /// Starts the first file at once, as `Fragment2DWriter::new` does. Every
    /// error of this writer names the file it concerns.
    pub fn new(dir: &Path, counter: Arc<AtomicUsize>, limit: u64) -> io::Result<Self> {
        let path = shard_path(dir, counter.fetch_add(1, Ordering::Relaxed));
        let writer = Fragment2DWriter::new(&path).map_err(|e| file_error(&path, e))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            counter,
            limit,
            current: Some((path, writer)),
            finished: Vec::new(),
            est_bytes: 0,
            flushed: false,
        })
    }

    /// Changes the limit for the files from now on (the open one included).
    pub fn set_limit(&mut self, limit: u64) {
        self.limit = limit;
    }

    pub fn write(&mut self, frag: &Fragment2D) -> io::Result<()> {
        if self.flushed {
            return Err(io::Error::new(io::ErrorKind::Other, "Writer already flushed"));
        }
        // Between two fragments: a file past the limit is finished first. A
        // file without fragments is never finished here, whatever the limit.
        if let Some((_, w)) = &self.current {
            if w.count() > 0 && w.est_bytes() >= self.limit {
                self.finish_current()?;
            }
        }
        if self.current.is_none() {
            let path = shard_path(&self.dir, self.counter.fetch_add(1, Ordering::Relaxed));
            let writer = Fragment2DWriter::new(&path).map_err(|e| file_error(&path, e))?;
            self.current = Some((path, writer));
        }
        if let Some((path, w)) = self.current.as_mut() {
            w.write(frag).map_err(|e| file_error(path, e))?;
        }
        self.est_bytes += frag.estimate_bytes() as u64;
        Ok(())
    }

    /// Finishes the open file, listed (with its estimate) also when its
    /// flush fails: the file is on disk either way.
    fn finish_current(&mut self) -> io::Result<()> {
        if let Some((path, mut w)) = self.current.take() {
            let flushed = w.flush().map_err(|e| file_error(&path, e));
            self.finished.push((path, w.est_bytes()));
            flushed?;
        }
        Ok(())
    }

    /// Finishes the last file. No file is started after this.
    pub fn flush(&mut self) -> io::Result<()> {
        self.flushed = true;
        self.finish_current()
    }

    /// Every file this writer started, in order, with the sum of
    /// `estimate_bytes()` of the fragments it holds: the finished ones and
    /// the open one.
    pub fn files(&self) -> impl Iterator<Item = (&Path, u64)> + '_ {
        self.finished.iter()
            .map(|(p, est)| (p.as_path(), *est))
            .chain(self.current.iter().map(|(p, w)| (p.as_path(), w.est_bytes())))
    }

    /// Sum of `estimate_bytes()` of the fragments written, over all files.
    pub fn est_bytes(&self) -> u64 {
        self.est_bytes
    }
}

/// Single-shard reader over one ZSTD-compressed fragment file.
struct ShardReader2D {
    reader: BufReader<zstd::stream::read::Decoder<'static, BufReader<File>>>,
    read_count: u64, // S1
    complete: bool,  // S1
}

impl ShardReader2D {
    fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let decoder = zstd::stream::read::Decoder::new(file)?;
        Ok(Self {
            reader: BufReader::with_capacity(1 << 20, decoder),
            read_count: 0,
            complete: false,
        })
    }

    fn read_next(&mut self) -> io::Result<Option<Fragment2D>> {
        let mut magic = [0u8; 4];
        match self.reader.read_exact(&mut magic) {
            Ok(()) => {}
            // S1 (mirrors fragment.rs): clean EOF only after the count trailer.
            Err(ref e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                if self.complete {
                    return Ok(None);
                }
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "shard truncated: missing end-of-shard count trailer (incomplete write)",
                ));
            }
            Err(e) => return Err(e),
        }
        if &magic == crate::fragment::TRAILER_MAGIC {
            let count = self.reader.read_u64::<LittleEndian>()?;
            let mut tend = [0u8; 4];
            self.reader.read_exact(&mut tend)?;
            if &tend != crate::fragment::TRAILER_END {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "shard trailer corrupt (bad end magic)",
                ));
            }
            if count != self.read_count {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "shard fragment-count mismatch: trailer={} read={}",
                        count, self.read_count
                    ),
                ));
            }
            self.complete = true;
            return Ok(None);
        }
        let with_ints = if &magic == MAGIC {
            false
        } else if &magic == INT_MAGIC {
            true
        } else {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Bad fragment2d magic"));
        };

        let feature_id: FeatureId = self.reader.read_u64::<LittleEndian>()?;
        let tile_z = self.reader.read_u32::<LittleEndian>()?;
        let tile_x = self.reader.read_u32::<LittleEndian>()?;
        let tile_y = self.reader.read_u32::<LittleEndian>()?;
        let attr = self.reader.read_u32::<LittleEndian>()?;
        let geom_type = self.reader.read_u8()?;
        let n_verts = self.reader.read_u32::<LittleEndian>()? as usize;

        // M5 (streaming_review.md, mirrored from fragment.rs): cap untrusted
        // lengths before allocating so a corrupt shard surfaces InvalidData
        // instead of aborting the process on a multi-GB allocation.
        const MAX_FRAGMENT_ITEMS: usize = 100_000_000;
        if n_verts > MAX_FRAGMENT_ITEMS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("implausible fragment2d vertex count {}", n_verts),
            ));
        }

        // XY: read f32 directly
        let mut xy = Vec::with_capacity(n_verts * 2);
        for _ in 0..n_verts * 2 {
            xy.push(self.reader.read_f32::<LittleEndian>()?);
        }

        // Ring lengths
        let n_rl = self.reader.read_u32::<LittleEndian>()? as usize;
        if n_rl > MAX_FRAGMENT_ITEMS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("implausible fragment2d ring count {}", n_rl),
            ));
        }
        let mut ring_lengths = Vec::with_capacity(n_rl);
        for _ in 0..n_rl {
            ring_lengths.push(self.reader.read_u32::<LittleEndian>()?);
        }
        let ring_lengths = ring_lengths.into_boxed_slice();

        // Int tags (MF2I only): a record that has the block holds at least one
        let ints = if with_ints {
            let n_ints = self.reader.read_u32::<LittleEndian>()? as usize;
            if n_ints == 0 || n_ints > MAX_FRAGMENT_ITEMS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("implausible fragment2d int tag count {}", n_ints),
                ));
            }
            let mut slots = Vec::with_capacity(n_ints);
            for _ in 0..n_ints {
                slots.push(match self.reader.read_u8()? {
                    0 => None,
                    1 => Some(self.reader.read_i64::<LittleEndian>()?),
                    flag => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("bad fragment2d int tag flag {}", flag),
                        ))
                    }
                });
            }
            IntTags::new(slots)
        } else {
            IntTags::default()
        };

        // End magic
        let mut end = [0u8; 4];
        self.reader.read_exact(&mut end)?;
        if &end != END_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Bad fragment2d end magic"));
        }

        self.read_count += 1; // S1
        Ok(Some(Fragment2D {
            feature_id, tile_z, tile_x, tile_y, attr,
            geom_type, xy, ring_lengths, ints,
        }))
    }
}

/// Fragment2D reader — reads from one or more ZSTD-compressed shard files.
pub struct Fragment2DReader {
    paths: Vec<PathBuf>,
    current_shard: Option<ShardReader2D>,
    current_index: usize,
}

impl Fragment2DReader {
    pub fn new(path: &Path) -> io::Result<Self> {
        let shard = ShardReader2D::open(path)?;
        Ok(Self {
            paths: vec![path.to_path_buf()],
            current_shard: Some(shard),
            current_index: 0,
        })
    }

    /// Open a reader over a directory of shard files (*.mf2d).
    pub fn open_dir(dir: &Path) -> io::Result<Self> {
        let paths: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().map_or(false, |ext| ext == "mf2d"))
            .collect();
        Self::from_paths(paths)
    }

    /// Open a reader over an EXPLICIT list of shard files (bounded read: the
    /// caller hands ONE byte-budget chunk of paths, not the whole frag_dir —
    /// mirrors `Fragment3DReader::from_paths`). Used by the bounded 2D Parquet
    /// path so peak resident scales with the chunk, not the corpus.
    pub fn from_paths(mut paths: Vec<PathBuf>) -> io::Result<Self> {
        paths.sort(); // deterministic order (stable chunk boundaries)
        if paths.is_empty() {
            return Ok(Self {
                paths,
                current_shard: None,
                current_index: 0,
            });
        }
        let shard = ShardReader2D::open(&paths[0])?;
        Ok(Self {
            paths,
            current_shard: Some(shard),
            current_index: 0,
        })
    }

    pub fn read_next(&mut self) -> io::Result<Option<Fragment2D>> {
        loop {
            if let Some(ref mut shard) = self.current_shard {
                if let Some(frag) = shard.read_next()? {
                    return Ok(Some(frag));
                }
                self.current_index += 1;
                if self.current_index < self.paths.len() {
                    self.current_shard = Some(ShardReader2D::open(&self.paths[self.current_index])?);
                    continue;
                } else {
                    self.current_shard = None;
                    return Ok(None);
                }
            } else {
                return Ok(None);
            }
        }
    }

    /// Read all fragments, grouped by tile key (z, x, y).
    pub fn read_all_grouped(&mut self) -> io::Result<ahash::AHashMap<(u32, u32, u32), Vec<Fragment2D>>> {
        use ahash::AHashMap;
        let mut groups: AHashMap<(u32, u32, u32), Vec<Fragment2D>> = AHashMap::new();
        while let Some(frag) = self.read_next()? {
            let key = (frag.tile_z, frag.tile_x, frag.tile_y);
            groups.entry(key).or_default().push(frag);
        }
        Ok(groups)
    }

    pub fn reset(&mut self) -> io::Result<()> {
        self.current_index = 0;
        if !self.paths.is_empty() {
            self.current_shard = Some(ShardReader2D::open(&self.paths[0])?);
        } else {
            self.current_shard = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roundtrip() {
        let dir = std::env::temp_dir().join("test_frag2d_roundtrip");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("shard_0.mf2d");

        let frag = Fragment2D {
            feature_id: 42,
            tile_z: 2,
            tile_x: 1,
            tile_y: 3,
            attr: NO_ATTR,
            geom_type: 3, // Polygon
            xy: vec![0.0f32, 0.0f32, 1.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 1.0f32],
            ring_lengths: vec![4].into(),
            ints: IntTags::default(),
        };

        {
            let mut writer = Fragment2DWriter::new(&path).unwrap();
            writer.write(&frag).unwrap();
            writer.write(&frag).unwrap();
            writer.flush().unwrap();
            assert_eq!(writer.count(), 2);
        }

        {
            let mut reader = Fragment2DReader::new(&path).unwrap();
            let f1 = reader.read_next().unwrap().unwrap();
            assert_eq!(f1.feature_id, 42);
            assert_eq!(f1.tile_z, 2);
            assert_eq!(f1.xy.len(), 8);
            assert_eq!(&*f1.ring_lengths, &[4]);
            assert!((f1.xy[0] - 0.0).abs() < 1e-6);

            let f2 = reader.read_next().unwrap().unwrap();
            assert_eq!(f2.feature_id, 42);
            let f3 = reader.read_next().unwrap();
            assert!(f3.is_none());
        }

        // Test reset
        {
            let mut reader = Fragment2DReader::new(&path).unwrap();
            let _f1 = reader.read_next().unwrap().unwrap();
            reader.reset().unwrap();
            let f1_again = reader.read_next().unwrap().unwrap();
            assert_eq!(f1_again.feature_id, 42);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_multi_shard_reader() {
        let dir = std::env::temp_dir().join("test_frag2d_multishard");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);

        let frag_a = Fragment2D {
            feature_id: 1,
            tile_z: 0, tile_x: 0, tile_y: 0,
            attr: 0,
            geom_type: 1,
            xy: vec![0.5f32, 0.5f32],
            ring_lengths: vec![].into(),
            ints: IntTags::default(),
        };
        let frag_b = Fragment2D {
            feature_id: 2,
            tile_z: 1, tile_x: 0, tile_y: 0,
            attr: NO_ATTR,
            geom_type: 2,
            xy: vec![0.0f32, 0.0f32, 1.0f32, 1.0f32],
            ring_lengths: vec![].into(),
            ints: IntTags::default(),
        };

        {
            let mut w0 = Fragment2DWriter::new(&dir.join("shard_000.mf2d")).unwrap();
            w0.write(&frag_a).unwrap();
            w0.flush().unwrap();
        }
        {
            let mut w1 = Fragment2DWriter::new(&dir.join("shard_001.mf2d")).unwrap();
            w1.write(&frag_b).unwrap();
            w1.flush().unwrap();
        }

        {
            let mut reader = Fragment2DReader::open_dir(&dir).unwrap();
            let groups = reader.read_all_grouped().unwrap();
            assert_eq!(groups.len(), 2);
            assert_eq!(groups[&(0, 0, 0)].len(), 1);
            assert_eq!(groups[&(1, 0, 0)].len(), 1);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_drop_flush() {
        let dir = std::env::temp_dir().join("test_frag2d_drop");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("shard_drop.mf2d");

        let frag = Fragment2D {
            feature_id: 7,
            tile_z: 0, tile_x: 0, tile_y: 0,
            attr: 2,
            geom_type: 1,
            xy: vec![0.3f32, 0.7f32],
            ring_lengths: vec![].into(),
            ints: IntTags::default(),
        };

        {
            let mut w = Fragment2DWriter::new(&path).unwrap();
            w.write(&frag).unwrap();
            // no flush — Drop should finalize ZSTD frame
        }
        let mut reader = Fragment2DReader::new(&path).unwrap();
        let f = reader.read_next().unwrap().unwrap();
        assert_eq!(f.feature_id, 7);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn feature_ids_past_32_bits_round_trip() {
        use crate::feature_id::MAX_FEATURE_ID;
        let dir = std::env::temp_dir().join(format!("test_frag2d_wide_ids_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shard_wide.mf2d");

        let ids: [FeatureId; 5] = [0, 4_294_967_295, 1 << 32, (1 << 32) + 1, MAX_FEATURE_ID];
        let frags: Vec<Fragment2D> = ids.iter().enumerate()
            .map(|(i, &fid)| Fragment2D {
                feature_id: fid,
                tile_z: 3, tile_x: i as u32, tile_y: 5,
                attr: if i % 2 == 0 { i as u32 } else { NO_ATTR },
                geom_type: 1,
                xy: vec![0.125 * i as f32, 0.5],
                ring_lengths: vec![].into(),
                ints: IntTags::default(),
            })
            .collect();
        {
            let mut w = Fragment2DWriter::new(&path).unwrap();
            for f in &frags {
                w.write(f).unwrap();
            }
            w.flush().unwrap();
        }

        let mut reader = Fragment2DReader::new(&path).unwrap();
        for want in &frags {
            let got = reader.read_next().unwrap().unwrap();
            // the id comes back whole, and the fields after it are where they were
            assert_eq!(
                (got.feature_id, got.tile_z, got.tile_x, got.tile_y, got.attr, got.geom_type),
                (want.feature_id, want.tile_z, want.tile_x, want.tile_y, want.attr, want.geom_type)
            );
            assert_eq!(got.xy, want.xy);
            assert_eq!(got.ring_lengths, want.ring_lengths);
        }
        assert!(reader.read_next().unwrap().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frag2d_cmp_orders_ids_across_2_to_the_32() {
        use std::cmp::Ordering;
        let mk = |fid| Fragment2D {
            feature_id: fid,
            tile_z: 1, tile_x: 1, tile_y: 1,
            attr: NO_ATTR,
            geom_type: 1,
            xy: vec![0.5, 0.5],
            ring_lengths: vec![].into(),
            ints: IntTags::default(),
        };
        let (a, b, c) = (mk(4_294_967_295), mk(4_294_967_296), mk(4_294_967_297));
        assert_eq!(frag2d_cmp(&a, &b), Ordering::Less);
        assert_eq!(frag2d_cmp(&b, &c), Ordering::Less);
        assert_eq!(frag2d_cmp(&a, &c), Ordering::Less);
        // a sort puts them in numeric order, whatever order they come in
        let mut v = vec![c.clone(), a.clone(), b.clone()];
        v.sort_by(frag2d_cmp);
        let order: Vec<_> = v.iter().map(|f| f.feature_id).collect();
        assert_eq!(order, vec![4_294_967_295, 4_294_967_296, 4_294_967_297]);
    }

    #[test]
    fn a_record_of_the_32_bit_layout_is_refused_as_bad_magic() {
        let dir = std::env::temp_dir().join(format!("test_frag2d_old_magic_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shard_old.mf2d");

        // one complete record as the layout with a 4-byte id wrote it (magic
        // MF2A), with its count trailer: a whole, valid shard of that version
        {
            let mut w = zstd::stream::write::Encoder::new(File::create(&path).unwrap(), 3).unwrap();
            w.write_all(b"MF2A").unwrap();
            w.write_u32::<LittleEndian>(42).unwrap(); // feature_id
            for v in [2u32, 1, 3, NO_ATTR] {
                w.write_u32::<LittleEndian>(v).unwrap(); // z, x, y, attr
            }
            w.write_u8(1).unwrap(); // a point
            w.write_u32::<LittleEndian>(1).unwrap();
            w.write_f32::<LittleEndian>(0.25).unwrap();
            w.write_f32::<LittleEndian>(0.75).unwrap();
            w.write_u32::<LittleEndian>(0).unwrap(); // no rings
            w.write_all(b"2END").unwrap();
            crate::fragment::write_shard_trailer(&mut w, 1).unwrap();
            w.finish().unwrap();
        }

        let mut reader = Fragment2DReader::new(&path).unwrap();
        match reader.read_next() {
            Err(e) => {
                assert_eq!(e.kind(), io::ErrorKind::InvalidData);
                assert_eq!(e.to_string(), "Bad fragment2d magic");
            }
            Ok(got) => panic!("a record of another layout was read: {:?}", got),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn attr_round_trips() {
        let dir = std::env::temp_dir().join("test_frag2d_attr");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("shard_attr.mf2d");

        let with_code = Fragment2D {
            feature_id: 3,
            tile_z: 2, tile_x: 1, tile_y: 3,
            attr: 7,
            geom_type: 1,
            xy: vec![0.25f32, 0.75f32],
            ring_lengths: vec![].into(),
            ints: IntTags::default(),
        };
        let without = Fragment2D {
            feature_id: 4,
            tile_z: 1, tile_x: 0, tile_y: 1,
            attr: NO_ATTR,
            geom_type: 3,
            xy: vec![0.0f32, 0.0f32, 1.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.0f32],
            ring_lengths: vec![4].into(),
            ints: IntTags::default(),
        };

        {
            let mut w = Fragment2DWriter::new(&path).unwrap();
            w.write(&with_code).unwrap();
            w.write(&without).unwrap();
            w.flush().unwrap();
        }

        let mut reader = Fragment2DReader::new(&path).unwrap();
        for want in [&with_code, &without] {
            let got = reader.read_next().unwrap().unwrap();
            assert_eq!(got.attr, want.attr);
            // the field sits between the tile key and the geometry: both still read back
            assert_eq!(
                (got.feature_id, got.tile_z, got.tile_x, got.tile_y, got.geom_type),
                (want.feature_id, want.tile_z, want.tile_x, want.tile_y, want.geom_type)
            );
            assert_eq!(got.xy, want.xy);
            assert_eq!(got.ring_lengths, want.ring_lengths);
        }
        assert!(reader.read_next().unwrap().is_none());
        assert_eq!(NO_ATTR, u32::MAX);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn writer_adds_up_the_estimate_of_what_it_writes() {
        let dir = std::env::temp_dir().join("test_frag2d_est_bytes");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);

        let point = Fragment2D {
            feature_id: 1,
            tile_z: 0, tile_x: 0, tile_y: 0,
            attr: 0,
            geom_type: 1,
            xy: vec![0.5f32, 0.5f32],
            ring_lengths: vec![].into(),
            ints: IntTags::default(),
        };
        let polygon = Fragment2D {
            feature_id: 2,
            tile_z: 1, tile_x: 0, tile_y: 1,
            attr: NO_ATTR,
            geom_type: 3,
            xy: vec![0.0f32, 0.0f32, 1.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32, 0.0f32],
            ring_lengths: vec![4].into(),
            ints: IntTags::default(),
        };
        // fixed part: the u64 id (8), four u32 (16), a u8 (1), two Vec headers (48)
        assert_eq!(point.estimate_bytes(), 81);
        assert_eq!(polygon.estimate_bytes(), 73 + 8 * 4 + 4);

        let mut w = Fragment2DWriter::new(&dir.join("shard_est.mf2d")).unwrap();
        assert_eq!(w.est_bytes(), 0);
        w.write(&point).unwrap();
        w.write(&polygon).unwrap();
        w.write(&point).unwrap();
        let want = (2 * point.estimate_bytes() + polygon.estimate_bytes()) as u64;
        assert_eq!(w.est_bytes(), want);
        // finishing the file does not change it
        w.flush().unwrap();
        assert_eq!(w.est_bytes(), want);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frag2d_cmp_is_a_total_order_on_distinct_fragments() {
        use std::cmp::Ordering;
        let mk = |fid: FeatureId, gt: u8, xy: Vec<f32>, rl: Vec<u32>, attr: u32| Fragment2D {
            feature_id: fid,
            tile_z: 1, tile_x: 1, tile_y: 1,
            attr,
            geom_type: gt,
            xy,
            ring_lengths: rl.into(),
            ints: IntTags::default(),
        };

        // (1) leads with feature_id: every later field points the other way here
        let a = mk(1, 3, vec![9.0; 8], vec![9], NO_ATTR);
        let b = mk(2, 1, vec![0.0; 2], vec![], 0);
        assert_eq!(frag2d_cmp(&a, &b), Ordering::Less);

        // (2) tie on feature_id -> geometry type
        let c = mk(1, 1, vec![9.0; 2], vec![], NO_ATTR);
        let d = mk(1, 3, vec![0.0; 8], vec![4], 0);
        assert_eq!(frag2d_cmp(&c, &d), Ordering::Less);

        // (3) tie through geometry type -> ring lengths
        let e = mk(1, 3, vec![9.0; 8], vec![3, 1], NO_ATTR);
        let f = mk(1, 3, vec![1.0; 8], vec![4], 0);
        assert_eq!(frag2d_cmp(&e, &f), Ordering::Less);

        // (4) a coordinate prefix sorts before its extension (length before elements)
        let g = mk(1, 2, vec![5.0, 5.0], vec![], NO_ATTR);
        let h = mk(1, 2, vec![0.0, 0.0, 0.0, 0.0], vec![], 0);
        assert_eq!(frag2d_cmp(&g, &h), Ordering::Less);

        // (5) then the coordinates in IEEE total order: -0.0 < +0.0, and a later pair decides
        let i = mk(1, 1, vec![-0.0, 0.5], vec![], NO_ATTR);
        let j = mk(1, 1, vec![0.0, 0.5], vec![], 0);
        assert_eq!(frag2d_cmp(&i, &j), Ordering::Less);
        let i2 = mk(1, 1, vec![0.25, 0.5], vec![], NO_ATTR);
        let j2 = mk(1, 1, vec![0.25, 0.75], vec![], 0);
        assert_eq!(frag2d_cmp(&i2, &j2), Ordering::Less);

        // (6) the property code breaks a tie on everything above
        let k = mk(1, 1, vec![0.5, 0.5], vec![], 0);
        let l = mk(1, 1, vec![0.5, 0.5], vec![], NO_ATTR);
        assert_eq!(frag2d_cmp(&k, &l), Ordering::Less);

        // (7) so does the tile key (constant inside one tile, where the sorts run)
        let mut m = mk(1, 1, vec![0.5, 0.5], vec![], 0);
        m.tile_x = 0;
        assert_eq!(frag2d_cmp(&m, &k), Ordering::Less);

        // (8) identical fragments compare Equal; distinct ones above never do
        let k2 = mk(1, 1, vec![0.5, 0.5], vec![], 0);
        assert_eq!(frag2d_cmp(&k, &k2), Ordering::Equal);

        let all = [&a, &b, &c, &d, &e, &f, &g, &h, &i, &j, &i2, &j2, &k, &l, &m];
        for (n, x) in all.iter().enumerate() {
            for (o, y) in all.iter().enumerate() {
                // antisymmetric, and Equal only for a fragment with itself
                assert_eq!(frag2d_cmp(x, y), frag2d_cmp(y, x).reverse());
                assert_eq!(frag2d_cmp(x, y) == Ordering::Equal, n == o, "{} vs {}", n, o);
            }
        }

        // the sorted order does not depend on the order the fragments came in
        let mut fwd: Vec<Fragment2D> = all.iter().map(|f| (*f).clone()).collect();
        let mut rev: Vec<Fragment2D> = fwd.iter().rev().cloned().collect();
        fwd.sort_by(frag2d_cmp);
        rev.sort_by(frag2d_cmp);
        for (x, y) in fwd.iter().zip(rev.iter()) {
            assert_eq!(frag2d_cmp(x, y), Ordering::Equal);
            assert_eq!(x.attr, y.attr);
        }
    }

    fn decompressed(path: &Path) -> Vec<u8> {
        zstd::stream::decode_all(File::open(path).unwrap()).unwrap()
    }

    fn point(fid: FeatureId, attr: u32, ints: Vec<Option<i64>>) -> Fragment2D {
        Fragment2D {
            feature_id: fid,
            tile_z: 2, tile_x: 1, tile_y: 3,
            attr,
            geom_type: 1,
            xy: vec![0.25f32, 0.75f32],
            ring_lengths: vec![].into(),
            ints: IntTags::new(ints),
        }
    }

    /// The bytes of a point record of the layout without int tags (MF2B), as
    /// the writer writes them, up to its end magic.
    fn mf2b_point_bytes(fid: u64, attr: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"MF2B");
        b.write_u64::<LittleEndian>(fid).unwrap();
        for v in [2u32, 1, 3, attr] {
            b.write_u32::<LittleEndian>(v).unwrap(); // z, x, y, attr
        }
        b.write_u8(1).unwrap(); // a point
        b.write_u32::<LittleEndian>(1).unwrap(); // one vertex
        b.write_f32::<LittleEndian>(0.25).unwrap();
        b.write_f32::<LittleEndian>(0.75).unwrap();
        b.write_u32::<LittleEndian>(0).unwrap(); // no rings
        b
    }

    fn trailer(count: u64) -> Vec<u8> {
        let mut b = Vec::new();
        crate::fragment::write_shard_trailer(&mut b, count).unwrap();
        b
    }

    #[test]
    fn a_record_without_int_tags_keeps_the_layout_it_had() {
        let dir = std::env::temp_dir().join(format!("test_frag2d_no_ints_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // the writer writes the MF2B bytes, exactly
        let path = dir.join("shard_new.mf2d");
        {
            let mut w = Fragment2DWriter::new(&path).unwrap();
            w.write(&point(42, 7, vec![])).unwrap();
            w.flush().unwrap();
        }
        let mut want = mf2b_point_bytes(42, 7);
        want.extend_from_slice(b"2END");
        want.extend_from_slice(&trailer(1));
        assert_eq!(decompressed(&path), want);

        // and a record of the MF2B layout reads back without int tags
        let old = dir.join("shard_old.mf2d");
        {
            let mut w = zstd::stream::write::Encoder::new(File::create(&old).unwrap(), 3).unwrap();
            w.write_all(&mf2b_point_bytes(9, NO_ATTR)).unwrap();
            w.write_all(b"2END").unwrap();
            crate::fragment::write_shard_trailer(&mut w, 1).unwrap();
            w.finish().unwrap();
        }
        let got = Fragment2DReader::new(&old).unwrap().read_next().unwrap().unwrap();
        assert_eq!((got.feature_id, got.attr, got.xy.clone()), (9, NO_ATTR, vec![0.25, 0.75]));
        assert!(got.ints.is_empty() && got.ints.slots().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn int_tags_round_trip_beside_records_without_them() {
        let dir = std::env::temp_dir().join(format!("test_frag2d_ints_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shard_ints.mf2d");

        let frags = [
            point(1, 0, vec![Some(123), None, Some(-4)]),
            Fragment2D {
                feature_id: 2,
                tile_z: 1, tile_x: 0, tile_y: 1,
                attr: NO_ATTR,
                geom_type: 3,
                xy: vec![0.0f32, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                ring_lengths: vec![4].into(),
                ints: IntTags::default(),
            },
            point(3, NO_ATTR, vec![Some(i64::MIN), Some(i64::MAX)]),
            point(4, 2, vec![None]),
            point(5, 2, vec![]),
        ];
        {
            let mut w = Fragment2DWriter::new(&path).unwrap();
            for f in &frags {
                w.write(f).unwrap();
            }
            w.flush().unwrap();
        }

        let mut reader = Fragment2DReader::new(&path).unwrap();
        for want in &frags {
            let got = reader.read_next().unwrap().unwrap();
            assert_eq!(
                (got.feature_id, got.tile_z, got.tile_x, got.tile_y, got.attr, got.geom_type),
                (want.feature_id, want.tile_z, want.tile_x, want.tile_y, want.attr, want.geom_type)
            );
            assert_eq!((&got.xy, &got.ring_lengths), (&want.xy, &want.ring_lengths));
            assert_eq!(got.ints.slots(), want.ints.slots());
            assert_eq!(got.estimate_bytes(), want.estimate_bytes());
        }
        assert!(reader.read_next().unwrap().is_none());

        // a record with int tags: magic MF2I, the fields of MF2B, then the
        // count, a flag per tag and the integers present, then the end magic
        let raw = decompressed(&path);
        let mut want = b"MF2I".to_vec();
        want.extend_from_slice(&mf2b_point_bytes(1, 0)[4..]);
        want.write_u32::<LittleEndian>(3).unwrap();
        want.write_u8(1).unwrap();
        want.write_i64::<LittleEndian>(123).unwrap();
        want.write_u8(0).unwrap();
        want.write_u8(1).unwrap();
        want.write_i64::<LittleEndian>(-4).unwrap();
        want.extend_from_slice(b"2END");
        assert_eq!(&raw[..want.len()], &want[..]);
        assert_eq!(want.len(), 49 + 4 + 3 + 2 * 8);
        // the polygon after it has the layout without int tags
        assert_eq!(&raw[want.len()..want.len() + 4], b"MF2B");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_corrupt_int_block_is_refused() {
        let dir = std::env::temp_dir().join(format!("test_frag2d_bad_ints_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // (count, flag): a flag other than 0 or 1, and a block without tags
        for (i, (count, flag, msg)) in [
            (1u32, Some(2u8), "bad fragment2d int tag flag 2"),
            (0, None, "implausible fragment2d int tag count 0"),
        ].into_iter().enumerate() {
            let path = dir.join(format!("shard_{}.mf2d", i));
            {
                let mut w = zstd::stream::write::Encoder::new(File::create(&path).unwrap(), 3).unwrap();
                w.write_all(b"MF2I").unwrap();
                w.write_all(&mf2b_point_bytes(1, 0)[4..]).unwrap();
                w.write_u32::<LittleEndian>(count).unwrap();
                if let Some(f) = flag {
                    w.write_u8(f).unwrap();
                    w.write_i64::<LittleEndian>(5).unwrap();
                }
                w.write_all(b"2END").unwrap();
                crate::fragment::write_shard_trailer(&mut w, 1).unwrap();
                w.finish().unwrap();
            }
            match Fragment2DReader::new(&path).unwrap().read_next() {
                Err(e) => {
                    assert_eq!(e.kind(), io::ErrorKind::InvalidData);
                    assert_eq!(e.to_string(), msg);
                }
                Ok(got) => panic!("a corrupt int block was read: {:?}", got),
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_estimate_counts_int_tags_and_an_empty_set_is_a_null_pointer() {
        // without int tags: what it was (`writer_adds_up_the_estimate_of_what_it_writes`)
        assert_eq!(point(1, 0, vec![]).estimate_bytes(), 81);
        // with n: their slice header and n slots of 16 bytes, whatever the values
        assert_eq!(point(1, 0, vec![Some(1), None]).estimate_bytes(), 81 + 16 + 2 * 16);
        assert_eq!(point(1, 0, vec![None, None]).estimate_bytes(), 81 + 16 + 2 * 16);
        assert_eq!(std::mem::size_of::<IntTags>(), std::mem::size_of::<usize>());
        assert!(IntTags::new(vec![]).is_empty());
        assert_eq!(IntTags::new(vec![None]).slots(), &[None]);
    }

    #[test]
    fn a_fragment_is_no_larger_in_memory_than_without_int_tags() {
        // The fields of a fragment without int tags, in their types.
        #[allow(dead_code)]
        struct WithoutIntTags {
            feature_id: FeatureId,
            tile_z: u32,
            tile_x: u32,
            tile_y: u32,
            attr: u32,
            geom_type: u8,
            xy: Vec<f32>,
            ring_lengths: Vec<u32>,
        }
        assert!(
            std::mem::size_of::<Fragment2D>() <= std::mem::size_of::<WithoutIntTags>(),
            "{} > {}", std::mem::size_of::<Fragment2D>(), std::mem::size_of::<WithoutIntTags>()
        );
    }

    #[test]
    fn frag2d_cmp_orders_by_int_tags_before_the_tile_key() {
        use std::cmp::Ordering;
        let (none, a, b) = (point(1, 0, vec![]), point(1, 0, vec![Some(1)]), point(1, 0, vec![Some(2)]));
        assert_eq!(frag2d_cmp(&none, &a), Ordering::Less);
        assert_eq!(frag2d_cmp(&a, &b), Ordering::Less);
        let mut b0 = b.clone();
        b0.tile_x = 0;
        assert_eq!(frag2d_cmp(&a, &b0), Ordering::Less); // the tags decide, not the tile
        assert_eq!(frag2d_cmp(&b, &b.clone()), Ordering::Equal);
    }

    /// Line fragments of 1 to 6 vertices, so their estimates differ.
    fn varied_fragments(n: u32) -> Vec<Fragment2D> {
        (0..n)
            .map(|i| {
                let n_verts = 1 + (i % 6) as usize;
                Fragment2D {
                    feature_id: FeatureId::from(i),
                    tile_z: 2, tile_x: i % 4, tile_y: i % 3,
                    attr: if i % 2 == 0 { i } else { NO_ATTR },
                    geom_type: 2,
                    xy: (0..2 * n_verts).map(|k| (i * 16 + k as u32) as f32 / 4096.0).collect(),
                    ring_lengths: vec![].into(),
                    ints: IntTags::default(),
                }
            })
            .collect()
    }

    fn mf2d_files(dir: &Path) -> Vec<PathBuf> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir).unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().map_or(false, |ext| ext == "mf2d"))
            .collect();
        paths.sort();
        paths
    }

    #[test]
    fn rotated_shards_each_end_with_a_valid_trailer() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let dir = std::env::temp_dir().join("test_frag2d_rotate");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let frags = varied_fragments(300);
        let total: u64 = frags.iter().map(|f| f.estimate_bytes() as u64).sum();
        let largest = frags.iter().map(|f| f.estimate_bytes() as u64).max().unwrap();
        let limit = 1_000u64;
        assert!(total > 20 * limit);

        // names continue from the folder's counter (3 files taken already)
        let counter = Arc::new(AtomicUsize::new(3));
        let mut w = RotatingFragment2DWriter::new(&dir, counter.clone(), limit).unwrap();
        for f in &frags {
            w.write(f).unwrap();
        }
        // the open file is listed before it is finished, with its estimate
        let before: Vec<(PathBuf, u64)> = w.files().map(|(p, e)| (p.to_path_buf(), e)).collect();
        w.flush().unwrap();
        let files: Vec<(PathBuf, u64)> = w.files().map(|(p, e)| (p.to_path_buf(), e)).collect();
        assert_eq!(before, files);
        assert_eq!(w.est_bytes(), total);
        assert_eq!(files.iter().map(|(_, e)| e).sum::<u64>(), total);

        // one name per file from the shared counter, in the order written
        let want: Vec<PathBuf> = (3..3 + files.len()).map(|id| shard_path(&dir, id)).collect();
        assert_eq!(files.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>(), want);
        assert_eq!(counter.load(Ordering::Relaxed), 3 + files.len());
        assert_eq!(want[0].file_name().unwrap(), "shard_003.mf2d");
        assert_eq!(mf2d_files(&dir).len(), files.len());
        // a file holds less than the limit plus one fragment, so at least:
        assert!(files.len() as u64 >= total / (limit + largest) && files.len() > 20);

        // every file read on its own ends with a trailer whose count matches
        // (else `read_next` errs), and holds what its estimate says
        let mut read_back: Vec<Fragment2D> = Vec::new();
        for (i, (path, est)) in files.iter().enumerate() {
            let mut reader = Fragment2DReader::new(path).unwrap();
            let (mut n, mut bytes) = (0u64, 0u64);
            while let Some(f) = reader.read_next().unwrap() {
                n += 1;
                bytes += f.estimate_bytes() as u64;
                read_back.push(f);
            }
            assert!(n > 0, "{} is empty", path.display());
            assert_eq!(bytes, *est, "{}", path.display());
            assert!(*est < limit + largest, "{}: {} bytes", path.display(), est);
            if i + 1 < files.len() {
                assert!(*est >= limit, "{} finished below the limit", path.display());
            }
        }
        // the files in order hold every fragment once, in the order written:
        // nothing lost or doubled at a rotation
        assert_eq!(read_back.len(), frags.len());
        for (got, want) in read_back.iter().zip(&frags) {
            assert_eq!(
                (got.feature_id, got.tile_z, got.tile_x, got.tile_y, got.attr, got.geom_type),
                (want.feature_id, want.tile_z, want.tile_x, want.tile_y, want.attr, want.geom_type)
            );
            assert_eq!(got.xy, want.xy);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rotating_writers_share_names_and_never_finish_an_empty_file() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;
        let dir = std::env::temp_dir().join("test_frag2d_rotate_edges");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let frags = varied_fragments(40);
        let counter = Arc::new(AtomicUsize::new(0));

        // under the limit: one file, created up front as before
        let mut one = RotatingFragment2DWriter::new(&dir, counter.clone(), u64::MAX).unwrap();
        // a limit of 0 rotates after every fragment, but never leaves an empty file
        let mut each = RotatingFragment2DWriter::new(&dir, counter.clone(), 0).unwrap();
        for f in &frags {
            one.write(f).unwrap();
            each.write(f).unwrap();
        }
        // a writer that never writes still finishes its one file
        let mut idle = RotatingFragment2DWriter::new(&dir, counter.clone(), 0).unwrap();
        for w in [&mut one, &mut each, &mut idle] {
            w.flush().unwrap();
        }
        assert_eq!(one.files().count(), 1);
        assert_eq!(each.files().count(), 40);
        assert_eq!(idle.files().count(), 1);
        assert_eq!(idle.files().next().unwrap().1, 0);

        // the writers took names from one counter: all distinct, all on disk,
        // including ids past 999, whose names no longer sort in creation order
        let mut names: Vec<PathBuf> = [&one, &each, &idle].iter()
            .flat_map(|w| w.files().map(|(p, _)| p.to_path_buf()).collect::<Vec<_>>())
            .collect();
        names.sort();
        let n = names.len();
        names.dedup();
        assert_eq!(names.len(), n);
        assert_eq!(mf2d_files(&dir), names);
        for (path, est) in each.files() {
            let mut r = Fragment2DReader::new(path).unwrap();
            assert_eq!(r.read_next().unwrap().unwrap().estimate_bytes() as u64, est);
            assert!(r.read_next().unwrap().is_none());
        }
        assert_eq!(shard_path(&dir, 1000).file_name().unwrap(), "shard_1000.mf2d");
        assert!(shard_path(&dir, 1000) < shard_path(&dir, 101));

        // writing after the last file is finished is an error, as for one file
        assert!(each.write(&frags[0]).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
