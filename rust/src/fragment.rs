/// Binary fragment format for disk-backed tile assembly.
///
/// During streaming ingestion, each feature is clipped to each tile at each
/// zoom level, producing "fragments". These are written to append-only
/// shard files (one per rayon thread) for full write parallelism.
/// During tile encoding, fragments from all shards are read back and merged.
///
/// Fragment binary format v3 (MJF3) — little-endian, ZSTD-compressed stream:
///   [4 bytes] magic: b"MJF3"  (inside the compressed stream; b"MJF2" was the
///             layout with a 4-byte feature_id, and a record of it is refused
///             as bad magic, not misread)
///   [8 bytes] feature_id: u64 (`FeatureId`)
///   [4 bytes] tile_z: u32
///   [4 bytes] tile_x: u32
///   [4 bytes] tile_y: u32
///   [4 bytes] tile_d: u32
///   [1 byte]  geom_type: u8
///   [4 bytes] n_vertices: u32
///   [n_vertices * 4 bytes] xy: pairs of f32 (flat x,y,x,y,...)
///   [n_vertices * 4 bytes] z: f32 values
///   [4 bytes] n_ring_lengths: u32
///   [n_ring_lengths * 4 bytes] ring_lengths: u32
///   [4 bytes] payload_end_magic: b"FEND"

use std::io::{self, Read, Write, BufWriter, BufReader};
use std::fs::File;
use std::path::{Path, PathBuf};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};

use crate::feature_id::FeatureId;

const MAGIC: &[u8; 4] = b"MJF3";
const END_MAGIC: &[u8; 4] = b"FEND";
// S1 (streaming_review.md): end-of-shard trailer = [TRAILER_MAGIC][count u64 LE]
// [TRAILER_END], written INSIDE the zstd stream immediately before finish().
// On read, its ABSENCE (clean EOF before the trailer) means the shard was
// truncated or its zstd frame was finished early — surfaced as an error rather
// than a silent EOF (the hole M2's panic-Drop fix only partially closed: a
// frame finished cleanly at a fragment boundary read as graceful EOF).
pub(crate) const TRAILER_MAGIC: &[u8; 4] = b"TEND";
pub(crate) const TRAILER_END: &[u8; 4] = b"DEND";

/// Write the S1 end-of-shard count trailer into a finalizing encoder. Shared by
/// the 2D fragment writer (same format-agnostic trailer).
pub(crate) fn write_shard_trailer<W: io::Write>(w: &mut W, count: u64) -> io::Result<()> {
    w.write_all(TRAILER_MAGIC)?;
    w.write_u64::<LittleEndian>(count)?;
    w.write_all(TRAILER_END)?;
    Ok(())
}

/// A single tile fragment — the clipped portion of one feature in one tile.
#[derive(Debug, Clone)]
pub struct Fragment3D {
    pub feature_id: FeatureId,
    pub tile_z: u32,
    pub tile_x: u32,
    pub tile_y: u32,
    pub tile_d: u32,
    pub geom_type: u8,
    pub xy: Vec<f32>,
    pub z: Vec<f32>,
    pub ring_lengths: Vec<u32>,
}

impl Fragment3D {
    /// Estimate the in-memory byte footprint of this fragment.
    ///
    /// Used by `_next_parquet_batch` to enforce a byte budget so that
    /// batches with a few giant fragments don't blow up memory.
    pub fn estimate_bytes(&self) -> usize {
        // the id + 4×u32 + 1×u8 + 3 Vec headers (ptr+len+cap = 24 bytes each)
        const FIXED: usize = 8 + 4 * 4 + 1 + 3 * 24;
        FIXED + self.xy.len() * 4 + self.z.len() * 4 + self.ring_lengths.len() * 4
    }
}

/// Deterministic TOTAL order over `Fragment3D`, used to canonicalize the order
/// of the fragments a feature contributes to a tile.
///
/// The parallel grouped read merges per-shard thread-local maps via a `DashMap`,
/// so the per-feature `Vec<Fragment3D>` order is nondeterministic across runs and
/// between serial/parallel reads. Consumers that are sensitive to that order —
/// notably the Neuroglancer multilod path, which merges a tile's fragments into
/// ONE shared `vertex_map` with first-occurrence index assignment — then produce
/// nondeterministic output bytes. Sorting each feature's fragments with this
/// comparator before consumption removes that nondeterminism at the source.
///
/// It is a STRICT REFINEMENT of `feature_id` (the leading field), so substituting
/// it for the existing `sort_by_key(|f| f.feature_id)` sites can only further-order
/// fragments that previously tied — it never reorders distinct feature_ids — and
/// therefore cannot change output that was already deterministic.
///
/// Distinct fragments never compare `Equal`: the geometry content (`ring_lengths`,
/// then `xy`/`z` via the IEEE-754 `total_cmp` total order) is the tiebreak, so the
/// sort is reproducible even for multiple distinct fragments sharing a tile.
pub fn frag_cmp(a: &Fragment3D, b: &Fragment3D) -> std::cmp::Ordering {
    a.feature_id
        .cmp(&b.feature_id)
        .then_with(|| a.tile_z.cmp(&b.tile_z))
        .then_with(|| a.tile_x.cmp(&b.tile_x))
        .then_with(|| a.tile_y.cmp(&b.tile_y))
        .then_with(|| a.tile_d.cmp(&b.tile_d))
        .then_with(|| a.geom_type.cmp(&b.geom_type))
        // ring_lengths: Vec<u32> has a native lexicographic Ord (no floats).
        .then_with(|| a.ring_lengths.cmp(&b.ring_lengths))
        // Compare lengths BEFORE elements so a prefix sorts before its extension
        // and the elementwise zip never under-reads.
        .then_with(|| a.xy.len().cmp(&b.xy.len()))
        .then_with(|| lex_f32(&a.xy, &b.xy))
        .then_with(|| a.z.len().cmp(&b.z.len()))
        .then_with(|| lex_f32(&a.z, &b.z))
}

/// Lexicographic compare of two f32 slices via the IEEE-754 totalOrder
/// (`f32::total_cmp`): deterministic and platform-independent, distinguishes
/// -0.0 < +0.0, and orders NaN without panicking — unlike `PartialOrd`. (Raw
/// `to_bits()` integer compare would mis-order negatives; `total_cmp` applies the
/// sign transform.) Lengths are compared by the caller before this is reached.
#[inline]
fn lex_f32(a: &[f32], b: &[f32]) -> std::cmp::Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        match x.total_cmp(y) {
            std::cmp::Ordering::Equal => continue,
            non_eq => return non_eq,
        }
    }
    std::cmp::Ordering::Equal
}

/// Append-only fragment writer with f32 + ZSTD compression.
///
/// Each writer owns one ZSTD-compressed file. For parallel ingestion,
/// create one writer per thread (sharded writes).
pub struct Fragment3DWriter {
    writer: Option<zstd::stream::write::Encoder<'static, BufWriter<File>>>,
    count: u64,
}

impl Fragment3DWriter {
    pub fn new(path: &Path) -> io::Result<Self> {
        let file = File::create(path)?;
        let buf = BufWriter::with_capacity(1 << 20, file); // 1 MB buffer
        let encoder = zstd::stream::write::Encoder::new(buf, 3)?; // level 3 = good speed/ratio
        Ok(Self {
            writer: Some(encoder),
            count: 0,
        })
    }

    pub fn write(&mut self, frag: &Fragment3D) -> io::Result<()> {
        let w = self.writer.as_mut()
            .ok_or_else(|| io::Error::new(io::ErrorKind::Other, "Writer already flushed"))?;

        let n_verts = frag.z.len() as u32;

        w.write_all(MAGIC)?;
        w.write_u64::<LittleEndian>(frag.feature_id)?;
        w.write_u32::<LittleEndian>(frag.tile_z)?;
        w.write_u32::<LittleEndian>(frag.tile_x)?;
        w.write_u32::<LittleEndian>(frag.tile_y)?;
        w.write_u32::<LittleEndian>(frag.tile_d)?;
        w.write_u8(frag.geom_type)?;
        w.write_u32::<LittleEndian>(n_verts)?;

        // XY: n_verts * 2 floats (f32)
        for &v in &frag.xy {
            w.write_f32::<LittleEndian>(v)?;
        }

        // Z: n_verts floats (f32)
        for &v in &frag.z {
            w.write_f32::<LittleEndian>(v)?;
        }

        // Ring lengths
        w.write_u32::<LittleEndian>(frag.ring_lengths.len() as u32)?;
        for &rl in &frag.ring_lengths {
            w.write_u32::<LittleEndian>(rl)?;
        }

        w.write_all(END_MAGIC)?;
        self.count += 1;
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        if let Some(mut encoder) = self.writer.take() {
            write_shard_trailer(&mut encoder, self.count)?; // S1
            encoder.finish()?;
        }
        Ok(())
    }

    pub fn count(&self) -> u64 {
        self.count
    }
}

/// Finalize the ZSTD frame on drop so rayon thread-local writers
/// are properly flushed when `for_each_init` drops them.
impl Drop for Fragment3DWriter {
    fn drop(&mut self) {
        // M2 (streaming_review.md): if this drop runs during a panic-unwind
        // (a worker died mid-write), do NOT finalize. Finishing the zstd frame
        // would make the truncated shard decode as a clean EOF — fragments
        // silently missing with no error anywhere. Leaving the frame
        // unfinished makes every subsequent reader surface an error for this
        // shard instead, which the collectors report.
        if std::thread::panicking() {
            return;
        }
        if let Some(mut encoder) = self.writer.take() {
            // S1: a clean (non-panic) drop is a legitimate finalize — write the
            // count trailer so the shard reads as complete. (A panic skips this
            // AND finish(), so a crashed worker's shard is detectably truncated.)
            let _ = write_shard_trailer(&mut encoder, self.count);
            let _ = encoder.finish(); // best-effort; can't propagate errors in Drop
        }
    }
}

/// Single-shard reader over one ZSTD-compressed fragment file.
struct ShardReader3D {
    reader: BufReader<zstd::stream::read::Decoder<'static, BufReader<File>>>,
    read_count: u64,  // S1: fragments returned so far (verified against the trailer)
    complete: bool,   // S1: set once the end-of-shard trailer is read+verified
}

impl ShardReader3D {
    fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let decoder = zstd::stream::read::Decoder::new(file)?;
        Ok(Self {
            reader: BufReader::with_capacity(1 << 20, decoder),
            read_count: 0,
            complete: false,
        })
    }

    fn read_next(&mut self) -> io::Result<Option<Fragment3D>> {
        let mut magic = [0u8; 4];
        match self.reader.read_exact(&mut magic) {
            Ok(()) => {}
            // S1: clean EOF is legitimate ONLY after the count trailer was read.
            // Otherwise the shard was truncated / its frame finished early —
            // surface it instead of silently dropping the missing fragments.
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
        if &magic == TRAILER_MAGIC {
            // S1: end-of-shard trailer [TEND][count u64 LE][DEND].
            let count = self.reader.read_u64::<LittleEndian>()?;
            let mut tend = [0u8; 4];
            self.reader.read_exact(&mut tend)?;
            if &tend != TRAILER_END {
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
        if &magic != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Bad fragment magic"));
        }

        let feature_id = self.reader.read_u64::<LittleEndian>()?;
        let tile_z = self.reader.read_u32::<LittleEndian>()?;
        let tile_x = self.reader.read_u32::<LittleEndian>()?;
        let tile_y = self.reader.read_u32::<LittleEndian>()?;
        let tile_d = self.reader.read_u32::<LittleEndian>()?;
        let geom_type = self.reader.read_u8()?;
        let n_verts = self.reader.read_u32::<LittleEndian>()? as usize;

        // M5 (streaming_review.md): sanity-cap untrusted lengths BEFORE
        // allocating. A corrupt (but zstd-valid) shard could otherwise request
        // a multi-GB Vec and abort the process — defeating the non-fatal
        // collect-errors contract (an OOM abort produces no errors.jsonl).
        // Any real fragment is orders of magnitude below this cap.
        const MAX_FRAGMENT_ITEMS: usize = 100_000_000;
        if n_verts > MAX_FRAGMENT_ITEMS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("implausible fragment vertex count {}", n_verts),
            ));
        }

        // XY: read f32
        let mut xy = Vec::with_capacity(n_verts * 2);
        for _ in 0..n_verts * 2 {
            xy.push(self.reader.read_f32::<LittleEndian>()?);
        }

        // Z: read f32
        let mut z = Vec::with_capacity(n_verts);
        for _ in 0..n_verts {
            z.push(self.reader.read_f32::<LittleEndian>()?);
        }

        // Ring lengths
        let n_rl = self.reader.read_u32::<LittleEndian>()? as usize;
        if n_rl > MAX_FRAGMENT_ITEMS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("implausible fragment ring count {}", n_rl),
            ));
        }
        let mut ring_lengths = Vec::with_capacity(n_rl);
        for _ in 0..n_rl {
            ring_lengths.push(self.reader.read_u32::<LittleEndian>()?);
        }

        // End magic
        let mut end = [0u8; 4];
        self.reader.read_exact(&mut end)?;
        if &end != END_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Bad fragment end magic"));
        }

        self.read_count += 1; // S1: counted against the trailer at end-of-shard
        Ok(Some(Fragment3D {
            feature_id, tile_z, tile_x, tile_y, tile_d,
            geom_type, xy, z, ring_lengths,
        }))
    }
}

/// Best-effort OS prefetch hint for a shard file.
///
/// Additive, non-load-bearing readahead to overlap open()+decode. Hints are
/// best-effort and silently ignored on filesystems that don't support them.
/// On Linux, uses `posix_fadvise(SEQUENTIAL|WILLNEED)`; on other Unix
/// (macOS/BSD), an `mmap` + `madvise(WILLNEED)`; on non-Unix (Windows) it is a
/// no-op (no portable hint). The handle is dropped immediately after the hint
/// is issued — the kernel hint persists past close.
#[cfg(target_os = "linux")]
pub(crate) fn prefetch_advise(path: &Path) {
    use std::os::unix::io::AsRawFd;
    if let Ok(f) = File::open(path) {
        let fd = f.as_raw_fd();
        // best-effort; ignore errors. (0, 0) = whole file.
        unsafe {
            libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_SEQUENTIAL);
            libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_WILLNEED);
        }
        // f drops here; hint persists in the kernel after close.
    }
}

// Other Unix (macOS/BSD): mmap + madvise(WILLNEED). `memmap2::Mmap::advise` and
// `memmap2::Advice` are `#[cfg(unix)]`, so this branch must EXCLUDE non-Unix
// targets — otherwise Windows fails to compile (E0599/E0433).
#[cfg(all(unix, not(target_os = "linux")))]
pub(crate) fn prefetch_advise(path: &Path) {
    if let Ok(f) = File::open(path) {
        // Safety: file is opened read-only and the mapping is not aliased
        // mutably; we only issue an advisory hint and drop the mapping.
        if let Ok(m) = unsafe { memmap2::Mmap::map(&f) } {
            let _ = m.advise(memmap2::Advice::WillNeed); // best-effort
        }
    }
}

// Non-Unix (e.g. Windows): no portable readahead hint — best-effort no-op.
#[cfg(not(unix))]
pub(crate) fn prefetch_advise(_path: &Path) {}

/// Parse one shard into a tile-keyed local map.
///
/// Uses the same byte loop as `ShardReader3D::read_next`. Each call opens its
/// OWN `ShardReader3D` (which is `!Sync`) so it is safe to invoke from many
/// rayon workers concurrently — no decoder is ever shared across threads.
fn parse_shard_grouped(
    path: &Path,
    fadvise: bool,
) -> io::Result<ahash::AHashMap<(u32, u32, u32, u32), Vec<Fragment3D>>> {
    use ahash::AHashMap;
    if fadvise {
        prefetch_advise(path);
    }
    let mut reader = ShardReader3D::open(path)?; // each worker owns its own decoder
    let mut local: AHashMap<(u32, u32, u32, u32), Vec<Fragment3D>> = AHashMap::new();
    while let Some(frag) = reader.read_next()? {
        let key = (frag.tile_z, frag.tile_x, frag.tile_y, frag.tile_d);
        local.entry(key).or_default().push(frag);
    }
    Ok(local)
}

/// Fragment3D reader — reads 3D fragments from one or more ZSTD-compressed shard files.
///
/// Transparently iterates through all shards in order.
pub struct Fragment3DReader {
    paths: Vec<PathBuf>,
    current_shard: Option<ShardReader3D>,
    current_index: usize,
}

impl Fragment3DReader {
    /// Open a reader over a single fragment file.
    pub fn new(path: &Path) -> io::Result<Self> {
        let shard = ShardReader3D::open(path)?;
        Ok(Self {
            paths: vec![path.to_path_buf()],
            current_shard: Some(shard),
            current_index: 0,
        })
    }

    /// Open a reader over a directory of shard files (*.mjf).
    pub fn open_dir(dir: &Path) -> io::Result<Self> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().map_or(false, |ext| ext == "mjf"))
            .collect();
        paths.sort(); // deterministic order

        if paths.is_empty() {
            return Ok(Self {
                paths,
                current_shard: None,
                current_index: 0,
            });
        }

        let shard = ShardReader3D::open(&paths[0])?;
        Ok(Self {
            paths,
            current_shard: Some(shard),
            current_index: 0,
        })
    }

    pub fn read_next(&mut self) -> io::Result<Option<Fragment3D>> {
        loop {
            if let Some(ref mut shard) = self.current_shard {
                if let Some(frag) = shard.read_next()? {
                    return Ok(Some(frag));
                }
                // Current shard exhausted — advance to next
                self.current_index += 1;
                if self.current_index < self.paths.len() {
                    self.current_shard = Some(ShardReader3D::open(&self.paths[self.current_index])?);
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

    /// Read all fragments, grouped by tile key.
    pub fn read_all_grouped(&mut self) -> io::Result<ahash::AHashMap<(u32, u32, u32, u32), Vec<Fragment3D>>> {
        use ahash::AHashMap;
        let mut groups: AHashMap<(u32, u32, u32, u32), Vec<Fragment3D>> = AHashMap::new();
        while let Some(frag) = self.read_next()? {
            let key = (frag.tile_z, frag.tile_x, frag.tile_y, frag.tile_d);
            groups.entry(key).or_default().push(frag);
        }
        Ok(groups)
    }

    /// Read all fragments, grouped by feature_id.
    ///
    /// Used by `generate_neuroglancer()` which needs segment-centric grouping
    /// (one mesh per feature) rather than tile-centric grouping.
    pub fn read_all_grouped_by_feature(&mut self) -> io::Result<ahash::AHashMap<FeatureId, Vec<Fragment3D>>> {
        use ahash::AHashMap;
        self.reset()?;
        let mut groups: AHashMap<FeatureId, Vec<Fragment3D>> = AHashMap::new();
        while let Some(frag) = self.read_next()? {
            groups.entry(frag.feature_id).or_default().push(frag);
        }
        Ok(groups)
    }

    /// Reset reader to beginning (reopens first shard).
    pub fn reset(&mut self) -> io::Result<()> {
        self.current_index = 0;
        if !self.paths.is_empty() {
            self.current_shard = Some(ShardReader3D::open(&self.paths[0])?);
        } else {
            self.current_shard = None;
        }
        Ok(())
    }

    /// Build a reader from an explicit list of shard paths WITHOUT opening any
    /// shard up front (lazy). The serial cursor starts at the beginning; the
    /// parallel read methods read only `self.paths` and never touch the cursor.
    ///
    /// Used by the chunked parallel Parquet path to construct a reader over a
    /// slice of the shard snapshot.
    pub fn from_paths(paths: Vec<PathBuf>) -> Self {
        Self {
            paths,
            current_shard: None,
            current_index: 0,
        }
    }

    /// Parallel sibling of `read_all_grouped`.
    ///
    /// Reads ONLY the immutable `self.paths` slice — never touches
    /// `current_shard`/`current_index`. Each rayon worker opens its own
    /// `ShardReader3D` (which is `!Sync`) via `parse_shard_grouped`, builds a
    /// thread-local `AHashMap`, then bulk-merges into a shared `DashMap`
    /// (mirroring `read_group_simplify_encode` at `streaming.rs:2018-2054`).
    ///
    /// Output equals the serial `read_all_grouped` as a multiset (same key set;
    /// per key the same multiset of fragments), modulo non-deterministic order.
    ///
    /// Per-shard errors are collected and surfaced as an `Err` (the serial path
    /// propagates via `?`; this matches that contract — errors are NOT swallowed).
    ///
    /// `io_threads == 0` uses the global rayon pool; `io_threads > 0` sizes a
    /// scoped pool to that count (the measured I/O knee, not nproc).
    pub fn read_all_grouped_parallel(
        &self,
        io_threads: usize,
        fadvise: bool,
    ) -> io::Result<ahash::AHashMap<(u32, u32, u32, u32), Vec<Fragment3D>>> {
        use dashmap::DashMap;
        use std::sync::Mutex;
        if self.paths.is_empty() {
            return Ok(ahash::AHashMap::new());
        }
        let groups: DashMap<(u32, u32, u32, u32), Vec<Fragment3D>> = DashMap::new();
        let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let run = || {
            use rayon::prelude::*;
            self.paths.par_iter().with_min_len(1).for_each(|p| {
                match parse_shard_grouped(p, fadvise) {
                    Ok(local) => {
                        for (k, mut v) in local {
                            groups.entry(k).or_default().extend(v.drain(..));
                        }
                    }
                    Err(e) => {
                        errors
                            .lock()
                            .unwrap()
                            .push(format!("{}: {}", p.display(), e));
                    }
                }
            });
        };
        if io_threads > 0 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(io_threads)
                .build()
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()))?;
            pool.install(run);
        } else {
            run(); // global pool
        }
        let errs = errors.into_inner().unwrap();
        if !errs.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("{} shard(s) failed to parse: {}", errs.len(), errs.join("; ")),
            ));
        }
        Ok(groups.into_iter().collect())
    }

    /// Parallel sibling of `read_all_grouped_by_feature`.
    ///
    /// Same par_iter + thread-local-map + `DashMap` merge pattern as
    /// `read_all_grouped_parallel`, but keyed by `feature_id` (the
    /// segment-centric grouping used by the Neuroglancer path). Reads ONLY
    /// `self.paths`; collects and surfaces per-shard errors as `Err`.
    pub fn read_all_grouped_by_feature_parallel(
        &self,
        io_threads: usize,
        fadvise: bool,
    ) -> io::Result<ahash::AHashMap<FeatureId, Vec<Fragment3D>>> {
        use ahash::AHashMap;
        use dashmap::DashMap;
        use std::sync::Mutex;
        if self.paths.is_empty() {
            return Ok(AHashMap::new());
        }
        let groups: DashMap<FeatureId, Vec<Fragment3D>> = DashMap::new();
        let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let run = || {
            use rayon::prelude::*;
            self.paths.par_iter().with_min_len(1).for_each(|p| {
                if fadvise {
                    prefetch_advise(p);
                }
                let mut reader = match ShardReader3D::open(p) {
                    Ok(r) => r,
                    Err(e) => {
                        errors
                            .lock()
                            .unwrap()
                            .push(format!("{}: {}", p.display(), e));
                        return;
                    }
                };
                let mut local: AHashMap<FeatureId, Vec<Fragment3D>> = AHashMap::new();
                loop {
                    match reader.read_next() {
                        Ok(Some(frag)) => {
                            local.entry(frag.feature_id).or_default().push(frag);
                        }
                        Ok(None) => break,
                        Err(e) => {
                            errors
                                .lock()
                                .unwrap()
                                .push(format!("{}: {}", p.display(), e));
                            // M2 (streaming_review.md): skip the WHOLE shard on
                            // a mid-shard error — matching the documented
                            // contract and the tile-keyed reader. Merging the
                            // pre-failure prefix would mix silent partial
                            // geometry into otherwise-healthy features.
                            local.clear();
                            break;
                        }
                    }
                }
                for (k, mut v) in local {
                    groups.entry(k).or_default().extend(v.drain(..));
                }
            });
        };
        if io_threads > 0 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(io_threads)
                .build()
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()))?;
            pool.install(run);
        } else {
            run(); // global pool
        }
        let errs = errors.into_inner().unwrap();
        if !errs.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("{} shard(s) failed to parse: {}", errs.len(), errs.join("; ")),
            ));
        }
        // Canonicalize each feature's fragment order — the DashMap merge above is
        // nondeterministic, and the NG multilod consumer is order-sensitive.
        let mut grouped: AHashMap<FeatureId, Vec<Fragment3D>> = groups.into_iter().collect();
        for v in grouped.values_mut() {
            v.sort_by(frag_cmp);
        }
        Ok(grouped)
    }

    /// Non-fatal sibling of `read_all_grouped_by_feature_parallel`.
    ///
    /// Identical par_iter + thread-local-map + `DashMap` merge, keyed by
    /// `feature_id`, but per-shard parse/open errors are **collected and
    /// returned alongside the partial map** instead of aborting the read. The
    /// healthy shards are still merged; a failing shard is skipped IN FULL —
    /// fragments decoded before a mid-shard error are dropped, never merged
    /// (M2, streaming_review.md), so geometry is all-or-nothing per shard. The caller
    /// (the WS-B feature-bucketed NG read) folds the returned errors into the
    /// `ErrorCollector` and continues — a corrupt shard is reported, not
    /// run-aborting, matching the non-fatal skip contract.
    ///
    /// WS-B BOUNDED READ: `(bucket_index, bucket_count)` apply a feature
    /// partition filter **inside each worker's per-shard decode loop** so only
    /// fragments whose feature_id hashes into this bucket are RETAINED — the
    /// rest are dropped immediately, never entering the thread-local or merged
    /// map. Thus per-bucket resident bytes ≈ corpus / k instead of the whole
    /// corpus materialized then filtered. The hash MUST match the NG caller's
    /// partition: `std::collections::hash_map::DefaultHasher`, `fid.hash(&mut
    /// h)` over the whole 64-bit id, `(h.finish() as usize) % k == b`.
    /// `bucket_count <= 1` is a no-filter sentinel (keep all) so non-bucketing
    /// callers are unaffected.
    ///
    /// Returns `(groups, errors)` where `errors` is `"<path>: <msg>"` strings,
    /// one per failed shard (in nondeterministic order). The returned map is a
    /// multiset equal to the healthy subset of the serial read RESTRICTED to
    /// this bucket.
    pub fn read_all_grouped_by_feature_parallel_collect_errors(
        &self,
        io_threads: usize,
        fadvise: bool,
        bucket_index: usize,
        bucket_count: usize,
    ) -> io::Result<(ahash::AHashMap<FeatureId, Vec<Fragment3D>>, Vec<String>)> {
        use ahash::AHashMap;
        use dashmap::DashMap;
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        use std::sync::Mutex;
        if self.paths.is_empty() {
            return Ok((AHashMap::new(), Vec::new()));
        }
        // `bucket_count <= 1` => keep everything (whole-corpus-equivalent).
        let filtering = bucket_count > 1;
        let groups: DashMap<FeatureId, Vec<Fragment3D>> = DashMap::new();
        let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let run = || {
            use rayon::prelude::*;
            self.paths.par_iter().with_min_len(1).for_each(|p| {
                if fadvise {
                    prefetch_advise(p);
                }
                let mut reader = match ShardReader3D::open(p) {
                    Ok(r) => r,
                    Err(e) => {
                        errors
                            .lock()
                            .unwrap()
                            .push(format!("{}: {}", p.display(), e));
                        return;
                    }
                };
                let mut local: AHashMap<FeatureId, Vec<Fragment3D>> = AHashMap::new();
                loop {
                    match reader.read_next() {
                        Ok(Some(frag)) => {
                            // WS-B: filter DURING decode — discard fragments not
                            // in this bucket immediately so the thread-local +
                            // merged maps hold only ~1/k of the corpus. Uses the
                            // SAME DefaultHasher partition as the NG caller.
                            if filtering {
                                let mut h = DefaultHasher::new();
                                frag.feature_id.hash(&mut h);
                                if (h.finish() as usize) % bucket_count != bucket_index {
                                    continue;
                                }
                            }
                            local.entry(frag.feature_id).or_default().push(frag);
                        }
                        Ok(None) => break,
                        Err(e) => {
                            errors
                                .lock()
                                .unwrap()
                                .push(format!("{}: {}", p.display(), e));
                            // M2 (streaming_review.md): drop the pre-failure
                            // prefix so a bad shard is truly SKIPPED (as the
                            // doc comment promises) instead of contributing
                            // silent partial geometry alongside its error.
                            local.clear();
                            break;
                        }
                    }
                }
                for (k, mut v) in local {
                    groups.entry(k).or_default().extend(v.drain(..));
                }
            });
        };
        if io_threads > 0 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(io_threads)
                .build()
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()))?;
            pool.install(run);
        } else {
            run(); // global pool
        }
        let errs = errors.into_inner().unwrap();
        // Canonicalize each feature's fragment order (see frag_cmp) so the
        // order-sensitive NG multilod consumer is run-to-run deterministic.
        let mut grouped: AHashMap<FeatureId, Vec<Fragment3D>> = groups.into_iter().collect();
        for v in grouped.values_mut() {
            v.sort_by(frag_cmp);
        }
        Ok((grouped, errs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// S1: a shard whose zstd frame is cleanly FINISHED but missing the
    /// end-of-shard count trailer (a truncation at a fragment boundary / early
    /// finish — the hole M2's panic-Drop fix did not close) must surface an
    /// error on read, NOT read as a silent EOF with fragments missing.
    #[test]
    fn shard_missing_count_trailer_is_detected() {
        let dir = std::env::temp_dir().join("test_frag_trailer_trunc_v1");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let full = dir.join("full.mjf");
        let frags: Vec<Fragment3D> = (0..3u32)
            .map(|i| Fragment3D {
                feature_id: FeatureId::from(i), tile_z: 1, tile_x: i, tile_y: 0, tile_d: 0, geom_type: 4,
                xy: vec![0.0, 0.0, 1.0, 0.0, 0.5, 1.0], z: vec![0.0, 1.0, 2.0],
                ring_lengths: vec![3],
            })
            .collect();
        {
            let mut w = Fragment3DWriter::new(&full).unwrap();
            for f in &frags {
                w.write(f).unwrap();
            }
            w.flush().unwrap(); // writes the S1 trailer
        }
        // complete shard reads all fragments, no error
        let mut r = ShardReader3D::open(&full).unwrap();
        let mut n = 0;
        while r.read_next().unwrap().is_some() {
            n += 1;
        }
        assert_eq!(n, frags.len());

        // forge a cleanly-finished frame with the 16-byte trailer stripped
        let dec = zstd::decode_all(&std::fs::read(&full).unwrap()[..]).unwrap();
        let strip = TRAILER_MAGIC.len() + 8 + TRAILER_END.len();
        let trunc = dir.join("trunc.mjf");
        std::fs::write(&trunc, zstd::encode_all(&dec[..dec.len() - strip], 3).unwrap()).unwrap();

        let mut r2 = ShardReader3D::open(&trunc).unwrap();
        let mut err = None;
        loop {
            match r2.read_next() {
                Ok(Some(_)) => continue,
                Ok(None) => break,
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        let err = err.expect("truncated shard (no trailer) must surface an error, not clean EOF");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("truncated"), "unexpected error: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_roundtrip() {
        let dir = std::env::temp_dir().join("test_frag_roundtrip_v2");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("shard_0.mjf");

        let frag = Fragment3D {
            feature_id: 42,
            tile_z: 2,
            tile_x: 1,
            tile_y: 3,
            tile_d: 0,
            geom_type: 5,
            xy: vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6],
            z: vec![0.7f32, 0.8, 0.9],
            ring_lengths: vec![3],
        };

        {
            let mut writer = Fragment3DWriter::new(&path).unwrap();
            writer.write(&frag).unwrap();
            writer.write(&frag).unwrap();
            writer.flush().unwrap();
            assert_eq!(writer.count(), 2);
        }

        {
            let mut reader = Fragment3DReader::new(&path).unwrap();
            let f1 = reader.read_next().unwrap().unwrap();
            assert_eq!(f1.feature_id, 42);
            assert_eq!(f1.tile_z, 2);
            assert_eq!(f1.xy.len(), 6);
            assert_eq!(f1.z.len(), 3);
            assert!((f1.xy[0] - 0.1f32).abs() < 1e-6);
            assert!((f1.z[0] - 0.7f32).abs() < 1e-6);

            let f2 = reader.read_next().unwrap().unwrap();
            assert_eq!(f2.feature_id, 42);
            let f3 = reader.read_next().unwrap();
            assert!(f3.is_none());
        }

        // Test reset
        {
            let mut reader = Fragment3DReader::new(&path).unwrap();
            let _f1 = reader.read_next().unwrap().unwrap();
            reader.reset().unwrap();
            let f1_again = reader.read_next().unwrap().unwrap();
            assert_eq!(f1_again.feature_id, 42);
            assert_eq!(f1_again.tile_z, 2);
        }

        // Verify compressed file is smaller than uncompressed would be
        let file_size = std::fs::metadata(&path).unwrap().len();
        assert!(file_size < 210, "Compressed file ({file_size} bytes) should be < 210 bytes");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_multi_shard_reader() {
        let dir = std::env::temp_dir().join("test_frag_multishard_v2");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);

        let frag_a = Fragment3D {
            feature_id: 1,
            tile_z: 0, tile_x: 0, tile_y: 0, tile_d: 0,
            geom_type: 5,
            xy: vec![0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0],
            z: vec![0.0f32, 0.0, 0.0],
            ring_lengths: vec![3],
        };
        let frag_b = Fragment3D {
            feature_id: 2,
            tile_z: 1, tile_x: 0, tile_y: 0, tile_d: 0,
            geom_type: 5,
            xy: vec![0.0f32, 0.0, 0.5, 0.0, 0.0, 0.5],
            z: vec![0.0f32, 0.0, 0.0],
            ring_lengths: vec![3],
        };

        // Write to two separate shards
        {
            let mut w0 = Fragment3DWriter::new(&dir.join("shard_000.mjf")).unwrap();
            w0.write(&frag_a).unwrap();
            w0.write(&frag_a).unwrap();
            w0.flush().unwrap();
        }
        {
            let mut w1 = Fragment3DWriter::new(&dir.join("shard_001.mjf")).unwrap();
            w1.write(&frag_b).unwrap();
            w1.flush().unwrap();
        }

        // open_dir reads both shards
        {
            let mut reader = Fragment3DReader::open_dir(&dir).unwrap();
            let groups = reader.read_all_grouped().unwrap();
            assert_eq!(groups.len(), 2);
            assert_eq!(groups[&(0, 0, 0, 0)].len(), 2);
            assert_eq!(groups[&(1, 0, 0, 0)].len(), 1);
        }

        // grouped by feature
        {
            let mut reader = Fragment3DReader::open_dir(&dir).unwrap();
            let by_feat = reader.read_all_grouped_by_feature().unwrap();
            assert_eq!(by_feat.len(), 2);
            assert_eq!(by_feat[&1].len(), 2);
            assert_eq!(by_feat[&2].len(), 1);
        }

        // reset works across shards
        {
            let mut reader = Fragment3DReader::open_dir(&dir).unwrap();
            let f1 = reader.read_next().unwrap().unwrap();
            assert_eq!(f1.feature_id, 1);
            // read rest
            while reader.read_next().unwrap().is_some() {}
            // reset and read again
            reader.reset().unwrap();
            let f1_again = reader.read_next().unwrap().unwrap();
            assert_eq!(f1_again.feature_id, 1);
        }

        // Drop-based flush (no explicit flush call)
        {
            let path = dir.join("shard_drop.mjf");
            {
                let mut w = Fragment3DWriter::new(&path).unwrap();
                w.write(&frag_a).unwrap();
                // no flush — Drop should finalize ZSTD frame
            }
            let mut reader = Fragment3DReader::new(&path).unwrap();
            let f = reader.read_next().unwrap().unwrap();
            assert_eq!(f.feature_id, 1);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Canonicalise a tile-keyed group map into a comparable form: for each
    /// key, the sorted multiset of feature_ids of its fragments. Order within
    /// the parallel path is non-deterministic by design, so we sort.
    fn canonical_grouped(
        m: &ahash::AHashMap<(u32, u32, u32, u32), Vec<Fragment3D>>,
    ) -> std::collections::BTreeMap<(u32, u32, u32, u32), Vec<FeatureId>> {
        let mut out: std::collections::BTreeMap<(u32, u32, u32, u32), Vec<FeatureId>> =
            std::collections::BTreeMap::new();
        for (k, v) in m {
            let mut fids: Vec<FeatureId> = v.iter().map(|f| f.feature_id).collect();
            fids.sort_unstable();
            out.insert(*k, fids);
        }
        out
    }

    #[test]
    fn test_read_all_grouped_parallel_matches_serial() {
        let dir = std::env::temp_dir().join("test_frag_parallel_v2");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);

        // Helper to build a fragment with a given feature/tile.
        let mk = |feature_id: FeatureId, tz: u32, tx: u32, ty: u32, td: u32| Fragment3D {
            feature_id,
            tile_z: tz,
            tile_x: tx,
            tile_y: ty,
            tile_d: td,
            geom_type: 5,
            xy: vec![0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0],
            z: vec![0.0f32, 0.0, 0.0],
            ring_lengths: vec![3],
        };

        // 3 shards with overlapping AND distinct tile keys so the merge path
        // (entry().or_default().extend) is exercised across shards.
        {
            let mut w0 = Fragment3DWriter::new(&dir.join("shard_000.mjf")).unwrap();
            w0.write(&mk(1, 0, 0, 0, 0)).unwrap();
            w0.write(&mk(2, 0, 0, 0, 0)).unwrap(); // same tile as above (within shard)
            w0.write(&mk(3, 1, 0, 0, 0)).unwrap();
            w0.flush().unwrap();
        }
        {
            let mut w1 = Fragment3DWriter::new(&dir.join("shard_001.mjf")).unwrap();
            w1.write(&mk(4, 0, 0, 0, 0)).unwrap(); // shared tile (0,0,0,0) across shards
            w1.write(&mk(5, 2, 1, 1, 0)).unwrap();
            w1.flush().unwrap();
        }
        {
            let mut w2 = Fragment3DWriter::new(&dir.join("shard_002.mjf")).unwrap();
            w2.write(&mk(6, 1, 0, 0, 0)).unwrap(); // shared tile (1,0,0,0) across shards
            w2.write(&mk(7, 3, 5, 5, 1)).unwrap();
            w2.flush().unwrap();
        }

        // Serial baseline.
        let mut serial_reader = Fragment3DReader::open_dir(&dir).unwrap();
        let serial = serial_reader.read_all_grouped().unwrap();

        // Parallel (io_threads=0 => global pool; fadvise off).
        let par_reader = Fragment3DReader::open_dir(&dir).unwrap();
        let parallel = par_reader.read_all_grouped_parallel(0, false).unwrap();

        // Same key set + per-key same sorted multiset of feature_ids.
        assert_eq!(canonical_grouped(&serial), canonical_grouped(&parallel));

        // Also verify scoped-pool path (io_threads>0) and fadvise=true.
        let par_reader2 = Fragment3DReader::open_dir(&dir).unwrap();
        let parallel2 = par_reader2.read_all_grouped_parallel(4, true).unwrap();
        assert_eq!(canonical_grouped(&serial), canonical_grouped(&parallel2));

        // by_feature parallel matches serial by_feature.
        let mut serial_feat_reader = Fragment3DReader::open_dir(&dir).unwrap();
        let serial_feat = serial_feat_reader.read_all_grouped_by_feature().unwrap();
        let par_feat_reader = Fragment3DReader::open_dir(&dir).unwrap();
        let parallel_feat = par_feat_reader
            .read_all_grouped_by_feature_parallel(0, false)
            .unwrap();
        let canon_feat = |m: &ahash::AHashMap<FeatureId, Vec<Fragment3D>>| {
            let mut out: std::collections::BTreeMap<FeatureId, usize> =
                std::collections::BTreeMap::new();
            for (k, v) in m {
                out.insert(*k, v.len());
            }
            out
        };
        assert_eq!(canon_feat(&serial_feat), canon_feat(&parallel_feat));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_read_all_grouped_parallel_single_shard() {
        let dir = std::env::temp_dir().join("test_frag_parallel_single_v2");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);

        let frag = Fragment3D {
            feature_id: 99,
            tile_z: 2,
            tile_x: 3,
            tile_y: 4,
            tile_d: 0,
            geom_type: 5,
            xy: vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6],
            z: vec![0.7f32, 0.8, 0.9],
            ring_lengths: vec![3],
        };
        {
            let mut w = Fragment3DWriter::new(&dir.join("only.mjf")).unwrap();
            w.write(&frag).unwrap();
            w.write(&frag).unwrap();
            w.flush().unwrap();
        }

        let mut serial_reader = Fragment3DReader::open_dir(&dir).unwrap();
        let serial = serial_reader.read_all_grouped().unwrap();
        let par_reader = Fragment3DReader::open_dir(&dir).unwrap();
        let parallel = par_reader.read_all_grouped_parallel(2, false).unwrap();

        assert_eq!(parallel.len(), 1);
        assert_eq!(parallel[&(2, 3, 4, 0)].len(), 2);
        assert_eq!(canonical_grouped(&serial), canonical_grouped(&parallel));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_read_all_grouped_parallel_empty_dir() {
        let dir = std::env::temp_dir().join("test_frag_parallel_empty_v2");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);

        // open_dir on an empty dir => empty paths.
        let reader = Fragment3DReader::open_dir(&dir).unwrap();
        let parallel = reader.read_all_grouped_parallel(4, true).unwrap();
        assert!(parallel.is_empty());

        let parallel_feat = reader
            .read_all_grouped_by_feature_parallel(0, false)
            .unwrap();
        assert!(parallel_feat.is_empty());

        // from_paths with empty vec => empty map, no panic.
        let empty_reader = Fragment3DReader::from_paths(Vec::new());
        assert!(empty_reader
            .read_all_grouped_parallel(0, false)
            .unwrap()
            .is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_read_all_grouped_parallel_propagates_shard_error() {
        // A corrupt/truncated shard must surface as Err, never be silently
        // skipped (matches the serial read_next `?` contract; guards against
        // the parquet cursor advancing past a broken shard = silent data loss).
        let dir = std::env::temp_dir().join("test_frag_parallel_corrupt_v2");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);

        let frag = Fragment3D {
            feature_id: 1,
            tile_z: 0,
            tile_x: 0,
            tile_y: 0,
            tile_d: 0,
            geom_type: 5,
            xy: vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6],
            z: vec![0.7f32, 0.8, 0.9],
            ring_lengths: vec![3],
        };
        {
            let mut w = Fragment3DWriter::new(&dir.join("a_valid.mjf")).unwrap();
            for _ in 0..3 {
                w.write(&frag).unwrap();
            }
            w.flush().unwrap();
        }
        // A second .mjf that is NOT a valid ZSTD stream: the decoder fails on
        // first read with a non-EOF error, which read_next propagates as Err
        // (a clean trailing truncation, by contrast, decodes as graceful EOF).
        std::fs::write(
            dir.join("b_corrupt.mjf"),
            b"NOT_A_VALID_ZSTD_FRAME________________________________",
        )
        .unwrap();

        let reader = Fragment3DReader::open_dir(&dir).unwrap();
        let res = reader.read_all_grouped_parallel(2, false);
        assert!(
            res.is_err(),
            "a corrupt/truncated shard must produce Err, not be silently skipped"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_read_by_feature_parallel_collect_errors_is_nonfatal() {
        // The NON-FATAL sibling used by the WS-B NG bucketed read must return the
        // HEALTHY shard's fragments AND a per-shard error string for the corrupt
        // shard — NOT abort. This is what lets the NG caller report a bad shard
        // exactly once while still emitting healthy-feature geometry.
        let dir = std::env::temp_dir().join("test_frag_by_feature_collect_errors");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);

        let frag = Fragment3D {
            feature_id: 7,
            tile_z: 0,
            tile_x: 0,
            tile_y: 0,
            tile_d: 0,
            geom_type: 5,
            xy: vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6],
            z: vec![0.7f32, 0.8, 0.9],
            ring_lengths: vec![3],
        };
        {
            let mut w = Fragment3DWriter::new(&dir.join("a_valid.mjf")).unwrap();
            for _ in 0..3 {
                w.write(&frag).unwrap();
            }
            w.flush().unwrap();
        }
        std::fs::write(
            dir.join("b_corrupt.mjf"),
            b"NOT_A_VALID_ZSTD_FRAME________________________________",
        )
        .unwrap();

        let reader = Fragment3DReader::open_dir(&dir).unwrap();
        // bucket_count == 0 => no-filter sentinel (keep all).
        let (groups, errs) = reader
            .read_all_grouped_by_feature_parallel_collect_errors(2, false, 0, 0)
            .expect("non-fatal variant must not abort on a bad shard");

        // Healthy shard's fragments survive.
        assert_eq!(groups.get(&7).map(|v| v.len()), Some(3));
        // The corrupt shard is reported exactly once.
        assert_eq!(errs.len(), 1, "expected one per-shard error, got {:?}", errs);
        assert!(errs[0].contains("b_corrupt.mjf"), "error must name the bad shard: {:?}", errs);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_by_feature_collect_errors_bucket_filter_partitions() {
        // WS-B: the (bucket_index, bucket_count) filter applied DURING decode
        // must partition the corpus — each bucket retains only the features
        // whose feature_id hashes into it, and the disjoint union over all
        // buckets reconstructs the full no-filter read EXACTLY (same key set,
        // same per-key fragment count). Hashing must match the NG caller.
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let dir = std::env::temp_dir().join("test_frag_bucket_filter_partition");
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);

        // Distinct feature_ids, small ones and ones on both sides of 2^32.
        let ids: Vec<FeatureId> = (0..10).chain((1 << 32) - 5..(1 << 32) + 5).collect();

        // Several distinct feature_ids spread across two shards.
        let mk = |fid: FeatureId| Fragment3D {
            feature_id: fid,
            tile_z: 0,
            tile_x: 0,
            tile_y: 0,
            tile_d: 0,
            geom_type: 5,
            xy: vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6],
            z: vec![0.7f32, 0.8, 0.9],
            ring_lengths: vec![3],
        };
        {
            let mut w0 = Fragment3DWriter::new(&dir.join("s0.mjf")).unwrap();
            let mut w1 = Fragment3DWriter::new(&dir.join("s1.mjf")).unwrap();
            for &fid in &ids {
                // Two fragments per feature, split across the two shards, so the
                // per-feature count is shard-independent (tests cross-shard merge
                // under filtering).
                w0.write(&mk(fid)).unwrap();
                w1.write(&mk(fid)).unwrap();
            }
            w0.flush().unwrap();
            w1.flush().unwrap();
        }

        // No-filter (sentinel) baseline.
        let base_reader = Fragment3DReader::open_dir(&dir).unwrap();
        let (base, base_errs) = base_reader
            .read_all_grouped_by_feature_parallel_collect_errors(2, false, 0, 0)
            .unwrap();
        assert!(base_errs.is_empty());
        // 20 features, 2 fragments each.
        assert_eq!(base.len(), 20);
        for fid in &ids {
            assert_eq!(base[fid].len(), 2);
        }

        let k = 4usize;
        let mut union: std::collections::BTreeMap<FeatureId, usize> =
            std::collections::BTreeMap::new();
        let mut non_empty_buckets = 0;
        for b in 0..k {
            let reader = Fragment3DReader::open_dir(&dir).unwrap();
            let (bucket, errs) = reader
                .read_all_grouped_by_feature_parallel_collect_errors(2, false, b, k)
                .unwrap();
            assert!(errs.is_empty());
            if !bucket.is_empty() {
                non_empty_buckets += 1;
            }
            for (fid, frags) in &bucket {
                // Every retained feature MUST belong to this bucket. The hash
                // is the production one over the whole 64-bit id.
                let mut h = DefaultHasher::new();
                fid.hash(&mut h);
                assert_eq!(
                    (h.finish() as usize) % k,
                    b,
                    "feature {} leaked into bucket {}",
                    fid,
                    b
                );
                let prev = union.insert(*fid, frags.len());
                assert!(prev.is_none(), "feature {} appeared in two buckets", fid);
            }
        }
        // Disjoint union over buckets == full no-filter read.
        assert_eq!(union.len(), base.len());
        for fid in &ids {
            assert_eq!(union[fid], 2, "feature {} lost fragments under bucketing", fid);
        }
        // the filter split the corpus (more than one bucket holds features)
        assert!(non_empty_buckets > 1, "all features fell into one bucket");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn feature_ids_past_32_bits_round_trip() {
        use crate::feature_id::MAX_FEATURE_ID;
        let dir = std::env::temp_dir().join(format!("test_frag3d_wide_ids_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shard_wide.mjf");

        let ids: [FeatureId; 5] = [0, 4_294_967_295, 1 << 32, (1 << 32) + 1, MAX_FEATURE_ID];
        let frags: Vec<Fragment3D> = ids.iter().enumerate()
            .map(|(i, &fid)| Fragment3D {
                feature_id: fid,
                tile_z: 3, tile_x: i as u32, tile_y: 5, tile_d: 7,
                geom_type: 5,
                xy: vec![0.125 * i as f32, 0.5, 0.25, 0.75, 0.5, 0.5],
                z: vec![0.1, 0.2, 0.3 + i as f32],
                ring_lengths: vec![3],
            })
            .collect();
        {
            let mut w = Fragment3DWriter::new(&path).unwrap();
            for f in &frags {
                w.write(f).unwrap();
            }
            w.flush().unwrap();
        }

        let mut reader = Fragment3DReader::new(&path).unwrap();
        for want in &frags {
            let got = reader.read_next().unwrap().unwrap();
            // the id comes back whole, and the fields after it are where they were
            assert_eq!(
                (got.feature_id, got.tile_z, got.tile_x, got.tile_y, got.tile_d, got.geom_type),
                (want.feature_id, want.tile_z, want.tile_x, want.tile_y, want.tile_d, want.geom_type)
            );
            assert_eq!(got.xy, want.xy);
            assert_eq!(got.z, want.z);
            assert_eq!(got.ring_lengths, want.ring_lengths);
        }
        assert!(reader.read_next().unwrap().is_none());

        // grouped by feature, ids on both sides of 2^32 stay apart
        let by_feat = Fragment3DReader::new(&path).unwrap().read_all_grouped_by_feature().unwrap();
        let mut keys: Vec<FeatureId> = by_feat.keys().copied().collect();
        keys.sort_unstable();
        assert_eq!(keys, ids.to_vec());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frag_cmp_orders_ids_across_2_to_the_32() {
        use std::cmp::Ordering;
        let mk = |fid: FeatureId| Fragment3D {
            feature_id: fid,
            tile_z: 1, tile_x: 1, tile_y: 1, tile_d: 1,
            geom_type: 5,
            xy: vec![0.5, 0.5],
            z: vec![0.5],
            ring_lengths: vec![1],
        };
        let (a, b, c) = (mk(4_294_967_295), mk(4_294_967_296), mk(4_294_967_297));
        assert_eq!(frag_cmp(&a, &b), Ordering::Less);
        assert_eq!(frag_cmp(&b, &c), Ordering::Less);
        assert_eq!(frag_cmp(&a, &c), Ordering::Less);
        // a sort puts them in numeric order, whatever order they come in; an id
        // whose low 32 bits are small does not sort before a smaller id
        let d = mk(1);
        let mut v = vec![c.clone(), a.clone(), d.clone(), b.clone()];
        v.sort_by(frag_cmp);
        let order: Vec<FeatureId> = v.iter().map(|f| f.feature_id).collect();
        assert_eq!(order, vec![1, 4_294_967_295, 4_294_967_296, 4_294_967_297]);
    }

    #[test]
    fn a_record_of_the_32_bit_layout_is_refused_as_bad_magic() {
        let dir = std::env::temp_dir().join(format!("test_frag3d_old_magic_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shard_000.mjf");

        // one complete record as the layout with a 4-byte id wrote it (magic
        // MJF2), with its count trailer: a whole, valid shard of that version,
        // as a temp folder left by an earlier version would hold it
        {
            let mut w = zstd::stream::write::Encoder::new(File::create(&path).unwrap(), 3).unwrap();
            w.write_all(b"MJF2").unwrap();
            w.write_u32::<LittleEndian>(42).unwrap(); // feature_id
            for v in [2u32, 1, 3, 0] {
                w.write_u32::<LittleEndian>(v).unwrap(); // z, x, y, d
            }
            w.write_u8(5).unwrap(); // a TIN
            w.write_u32::<LittleEndian>(3).unwrap(); // three vertices
            for v in [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6] {
                w.write_f32::<LittleEndian>(v).unwrap(); // xy
            }
            for v in [0.7f32, 0.8, 0.9] {
                w.write_f32::<LittleEndian>(v).unwrap(); // z
            }
            w.write_u32::<LittleEndian>(1).unwrap(); // one ring
            w.write_u32::<LittleEndian>(3).unwrap();
            w.write_all(b"FEND").unwrap();
            write_shard_trailer(&mut w, 1).unwrap();
            w.finish().unwrap();
        }

        let mut reader = Fragment3DReader::new(&path).unwrap();
        match reader.read_next() {
            Err(e) => {
                assert_eq!(e.kind(), io::ErrorKind::InvalidData);
                assert_eq!(e.to_string(), "Bad fragment magic");
            }
            Ok(got) => panic!("a record of the old layout was read: {:?}", got),
        }

        // the parallel readers refuse it too: the tile-keyed one fails, and the
        // feature-keyed one used by Neuroglancer reports the shard and keeps
        // nothing of it
        let paths = vec![path.clone()];
        assert!(Fragment3DReader::from_paths(paths.clone()).read_all_grouped_parallel(1, false).is_err());
        let (groups, errs) = Fragment3DReader::from_paths(paths)
            .read_all_grouped_by_feature_parallel_collect_errors(1, false, 0, 0)
            .unwrap();
        assert!(groups.is_empty(), "a record of the old layout was kept: {:?}", groups.keys());
        assert_eq!(errs.len(), 1, "{:?}", errs);
        assert!(errs[0].contains("Bad fragment magic"), "{:?}", errs);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn estimate_bytes_counts_an_8_byte_id() {
        let mk = |xy: Vec<f32>, z: Vec<f32>, ring_lengths: Vec<u32>| Fragment3D {
            feature_id: 1,
            tile_z: 1, tile_x: 0, tile_y: 0, tile_d: 0,
            geom_type: 5,
            xy, z, ring_lengths,
        };
        // the id (8), four u32 (16), a u8 (1) and three Vec headers (72) ...
        assert_eq!(mk(vec![], vec![], vec![]).estimate_bytes(), 97);
        // ... then 4 bytes per coordinate and per ring length
        let tri = mk(vec![0.0; 6], vec![0.0; 3], vec![3]);
        assert_eq!(tri.estimate_bytes(), 97 + 6 * 4 + 3 * 4 + 4);
    }

    #[test]
    fn frag_cmp_is_deterministic_total_order() {
        use std::cmp::Ordering;
        let mk = |fid: FeatureId, gt: u8, xy: Vec<f32>, z: Vec<f32>, rl: Vec<u32>| Fragment3D {
            feature_id: fid,
            tile_z: 1,
            tile_x: 1,
            tile_y: 1,
            tile_d: 1,
            geom_type: gt,
            xy,
            z,
            ring_lengths: rl,
        };

        // (1) leads with feature_id — strict refinement of the old sort_by_key key.
        let a = mk(1, 5, vec![9.0], vec![9.0], vec![9]);
        let b = mk(2, 4, vec![0.0], vec![0.0], vec![1]);
        assert_eq!(frag_cmp(&a, &b), Ordering::Less);

        // (2) tie on the 6-tuple -> ring_lengths breaks it.
        let c = mk(1, 5, vec![0.0], vec![0.0], vec![3]);
        let d = mk(1, 5, vec![0.0], vec![0.0], vec![4]);
        assert_eq!(frag_cmp(&c, &d), Ordering::Less);

        // (3) tie through ring_lengths -> xy content breaks it.
        let e = mk(1, 5, vec![0.0, 0.0], vec![0.0], vec![3]);
        let f = mk(1, 5, vec![0.0, 1.0], vec![0.0], vec![3]);
        assert_eq!(frag_cmp(&e, &f), Ordering::Less);

        // (4) prefix sorts before extension (length compared before elements).
        let g = mk(1, 5, vec![0.0], vec![0.0], vec![3]);
        let h = mk(1, 5, vec![0.0, 0.0], vec![0.0], vec![3]);
        assert_eq!(frag_cmp(&g, &h), Ordering::Less);

        // (5) -0.0 vs +0.0 resolves deterministically (total_cmp: -0.0 < +0.0),
        //     and is NOT Equal (harmless: such a pair encodes to identical bytes).
        let i = mk(1, 5, vec![-0.0], vec![0.0], vec![3]);
        let j = mk(1, 5, vec![0.0], vec![0.0], vec![3]);
        assert_eq!(frag_cmp(&i, &j), Ordering::Less);

        // (6) byte-identical fragments compare Equal; distinct ones never do.
        let k1 = mk(7, 5, vec![1.0, 2.0], vec![3.0], vec![3]);
        let k2 = mk(7, 5, vec![1.0, 2.0], vec![3.0], vec![3]);
        assert_eq!(frag_cmp(&k1, &k2), Ordering::Equal);

        // antisymmetry: cmp(a,b) == cmp(b,a).reverse() for every pair.
        for (x, y) in [(&a, &b), (&c, &d), (&e, &f), (&g, &h), (&i, &j)] {
            assert_eq!(frag_cmp(x, y), frag_cmp(y, x).reverse());
        }
    }
}
