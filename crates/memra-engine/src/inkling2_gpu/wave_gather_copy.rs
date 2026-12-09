use rayon_core::ThreadPool;
use std::collections::HashMap;
use std::fs::File;
use std::sync::{
    Mutex, OnceLock, RwLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

const RAM_CACHE_SHARDS: usize = 64;
const PINNED_SLAB_BYTES: usize = 64 << 20;
static DECODE_INSERT_ENABLED: AtomicBool = AtomicBool::new(true);
/// Set once pinned expert copies were preloaded: lookups must resolve even with no tmpfs.
static PRELOADED: AtomicBool = AtomicBool::new(false);
/// Sorted, disjoint host ranges (start, end) that were registered with the CUDA driver in place
/// (page-locked mmap or tmpfs pages). Spans inside them are DMA sources without any copy.
static PINNED_SOURCES: OnceLock<Vec<(usize, usize)>> = OnceLock::new();

pub(crate) fn install_pinned_sources(ranges: Vec<(usize, usize)>) -> Result<(), String> {
    if ranges.windows(2).any(|w| w[0].1 > w[1].0) || ranges.iter().any(|r| r.0 >= r.1) {
        return Err("pinned source ranges must be sorted and disjoint".into());
    }
    PINNED_SOURCES
        .set(ranges)
        .map_err(|_| "pinned source ranges were already installed".to_string())
}

fn pinned_range_of(start: usize, len: usize) -> Option<usize> {
    let ranges = PINNED_SOURCES.get()?;
    let i = ranges.partition_point(|r| r.0 <= start).checked_sub(1)?;
    (start.checked_add(len)? <= ranges[i].1).then_some(i)
}

/// Drop this process's page-cache view of a pageable model span after a synchronous copy.
/// gVisor keeps touched file pages resident until MADV_DONTNEED; only whole pages inside the
/// span are released, never pinned or tmpfs ranges.
pub(crate) fn release_span(source: &[u8]) {
    #[cfg(target_os = "linux")]
    {
        if source.len() < 8192 || pinned_view(source).is_some() {
            return;
        }
        let start = source.as_ptr() as usize;
        let lo = start.next_multiple_of(4096);
        let hi = (start + source.len()) / 4096 * 4096;
        if hi > lo {
            // SAFETY: read-only shared file mapping owned by the model for the process lifetime.
            unsafe { libc::madvise(lo as *mut libc::c_void, hi - lo, libc::MADV_DONTNEED) };
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = source;
}

pub(crate) fn pinned_sources_installed() -> bool {
    PINNED_SOURCES.get().is_some_and(|r| !r.is_empty())
}

/// A span that already lives in registered memory, with the lifetime of the process mapping.
fn pinned_view(source: &[u8]) -> Option<&'static [u8]> {
    pinned_range_of(source.as_ptr() as usize, source.len())?;
    // SAFETY: registered ranges come from model mappings that stay mapped until process exit.
    Some(unsafe { std::slice::from_raw_parts(source.as_ptr(), source.len()) })
}

/// Physically adjacent spans inside one registered range form one DMA source.
fn pinned_joined(ranges: &[&[u8]]) -> Option<&'static [u8]> {
    let first = ranges.first()?;
    let start = first.as_ptr() as usize;
    let mut end = start;
    for r in ranges {
        if r.as_ptr() as usize != end {
            return None;
        }
        end += r.len();
    }
    let index = pinned_range_of(start, end - start)?;
    let _ = index;
    // SAFETY: as in pinned_view; the joined extent lies inside one registered range.
    Some(unsafe { std::slice::from_raw_parts(first.as_ptr(), end - start) })
}

struct SlabState {
    ptr: *mut u8,
    pos: usize,
    cap: usize,
}

unsafe impl Send for SlabState {}

struct PinnedSlabPool {
    state: Mutex<SlabState>,
}

impl PinnedSlabPool {
    fn new() -> Self {
        Self {
            state: Mutex::new(SlabState {
                ptr: std::ptr::null_mut(),
                pos: 0,
                cap: 0,
            }),
        }
    }

    fn alloc(&self, len: usize) -> Option<&'static mut [u8]> {
        if len == 0 {
            return None;
        }
        let aligned = (len + 63) & !63;
        let mut guard = self.state.lock().ok()?;
        if guard.pos.saturating_add(aligned) > guard.cap {
            let chunk = PINNED_SLAB_BYTES.max(aligned);
            let raw = unsafe { cudarc::driver::result::malloc_host(chunk, 0) }.ok()?;
            guard.ptr = raw.cast::<u8>();
            guard.pos = 0;
            guard.cap = chunk;
        }
        let ptr = unsafe { guard.ptr.add(guard.pos) };
        guard.pos += aligned;
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }
}

struct HostRamCache {
    shards: [RwLock<HashMap<(usize, usize), &'static [u8]>>; RAM_CACHE_SHARDS],
    pool: PinnedSlabPool,
    used_bytes: AtomicU64,
    max_bytes: u64,
}

impl HostRamCache {
    fn new(max_bytes: u64) -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(HashMap::new())),
            pool: PinnedSlabPool::new(),
            used_bytes: AtomicU64::new(0),
            max_bytes,
        }
    }

    #[inline]
    fn shard_idx(ptr: usize, tag: usize) -> usize {
        let mut h =
            ptr.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ tag.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 30;
        h & (RAM_CACHE_SHARDS - 1)
    }

    fn reserve(&self, len: u64) -> bool {
        let prev = self.used_bytes.fetch_add(len, Ordering::Relaxed);
        if prev.saturating_add(len) > self.max_bytes {
            self.used_bytes.fetch_sub(len, Ordering::Relaxed);
            return false;
        }
        true
    }

    fn get_or_insert(&self, source: &[u8]) -> Option<&'static [u8]> {
        if let Some(view) = pinned_view(source) {
            return Some(view);
        }
        if source.is_empty() {
            return None;
        }
        let key = (source.as_ptr() as usize, source.len());
        let shard = &self.shards[Self::shard_idx(key.0, key.1)];
        if let Ok(guard) = shard.read()
            && let Some(&hit) = guard.get(&key)
        {
            return Some(hit);
        }
        if self.max_bytes == 0 {
            return None;
        }
        if !DECODE_INSERT_ENABLED.load(Ordering::Relaxed) || !self.reserve(source.len() as u64) {
            return None;
        }
        let Some(dst) = self.pool.alloc(source.len()) else {
            self.used_bytes
                .fetch_sub(source.len() as u64, Ordering::Relaxed);
            return None;
        };
        dst.copy_from_slice(source);
        let slice: &'static [u8] = dst;
        if let Ok(mut guard) = shard.write() {
            let entry = guard.entry(key).or_insert(slice);
            return Some(*entry);
        }
        Some(slice)
    }

    fn get_or_insert_contiguous(&self, ranges: &[&[u8]]) -> Option<&'static [u8]> {
        if let Some(joined) = pinned_joined(ranges) {
            return Some(joined);
        }
        if ranges.iter().all(|r| pinned_view(r).is_some()) {
            // Per-span DMA straight from registered pages beats a staging copy.
            return None;
        }
        if ranges.is_empty() {
            return None;
        }
        if ranges.len() == 1 {
            return self.get_or_insert(ranges[0]);
        }
        let total: usize = ranges.iter().map(|r| r.len()).sum();
        if total == 0 {
            return None;
        }
        let tag = total | (ranges.len() << 48);
        let key = (ranges[0].as_ptr() as usize, tag);
        let shard = &self.shards[Self::shard_idx(key.0, key.1)];
        if let Ok(guard) = shard.read()
            && let Some(&hit) = guard.get(&key)
        {
            return Some(hit);
        }
        if self.max_bytes == 0 {
            return None;
        }
        if !DECODE_INSERT_ENABLED.load(Ordering::Relaxed) || !self.reserve(total as u64) {
            return None;
        }
        let Some(dst) = self.pool.alloc(total) else {
            self.used_bytes.fetch_sub(total as u64, Ordering::Relaxed);
            return None;
        };
        let mut pos = 0usize;
        for &r in ranges {
            let end = pos + r.len();
            dst[pos..end].copy_from_slice(r);
            pos = end;
        }
        let slice: &'static [u8] = dst;
        if let Ok(mut guard) = shard.write() {
            let entry = guard.entry(key).or_insert(slice);
            return Some(*entry);
        }
        Some(slice)
    }
}

impl HostRamCache {
    /// Copy one expert's spans into pinned slab memory once, ignoring the decode gate and
    /// budget: the caller budgets preloads. Registers the joined key and every span key.
    fn preload(&self, ranges: &[&[u8]]) -> Option<usize> {
        let total: usize = ranges.iter().map(|r| r.len()).sum();
        if total == 0 {
            return None;
        }
        let dst = self.pool.alloc(total)?;
        let mut pos = 0usize;
        for &r in ranges {
            dst[pos..pos + r.len()].copy_from_slice(r);
            pos += r.len();
        }
        let whole: &'static [u8] = dst;
        self.used_bytes.fetch_add(total as u64, Ordering::Relaxed);
        if ranges.len() > 1 {
            let key = (ranges[0].as_ptr() as usize, total | (ranges.len() << 48));
            if let Ok(mut g) = self.shards[Self::shard_idx(key.0, key.1)].write() {
                g.insert(key, whole);
            }
        }
        let mut pos = 0usize;
        for &r in ranges {
            let key = (r.as_ptr() as usize, r.len());
            if let Ok(mut g) = self.shards[Self::shard_idx(key.0, key.1)].write() {
                g.insert(key, &whole[pos..pos + r.len()]);
            }
            pos += r.len();
        }
        Some(total)
    }
}

/// Preload one expert into pinned host memory; returns copied bytes or None when pinned
/// allocation failed.
pub(crate) fn preload_expert(ranges: &[&[u8]]) -> Option<usize> {
    host_ram_cache().preload(ranges)
}

/// Pinned slab bytes for a caller that fills them itself (O_DIRECT preload).
pub(crate) fn alloc_pinned(len: usize) -> Option<&'static mut [u8]> {
    host_ram_cache().pool.alloc(len)
}

/// Publish a filled pinned copy of one expert's spans (same keys as preload).
pub(crate) fn publish_expert(ranges: &[&[u8]], whole: &'static [u8]) {
    PRELOADED.store(true, Ordering::Relaxed);
    let cache = host_ram_cache();
    let total: usize = ranges.iter().map(|r| r.len()).sum();
    cache.used_bytes.fetch_add(total as u64, Ordering::Relaxed);
    if ranges.len() > 1 {
        let key = (ranges[0].as_ptr() as usize, total | (ranges.len() << 48));
        if let Ok(mut g) = cache.shards[HostRamCache::shard_idx(key.0, key.1)].write() {
            g.insert(key, whole);
        }
    }
    let mut pos = 0usize;
    for &r in ranges {
        let key = (r.as_ptr() as usize, r.len());
        if let Ok(mut g) = cache.shards[HostRamCache::shard_idx(key.0, key.1)].write() {
            g.insert(key, &whole[pos..pos + r.len()]);
        }
        pos += r.len();
    }
}

pub(crate) fn host_ram_cache_bytes() -> u64 {
    host_ram_cache().used_bytes.load(Ordering::Relaxed)
}

fn host_ram_cache() -> &'static HostRamCache {
    static CACHE: OnceLock<HostRamCache> = OnceLock::new();
    CACHE.get_or_init(|| {
        let gib: u64 = std::env::var("MEMRA_INKLING_HOST_RAM_CACHE_GIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64);
        HostRamCache::new(gib.saturating_mul(1024 * 1024 * 1024))
    })
}

pub(crate) fn set_ram_cache_insert(enabled: bool) {
    DECODE_INSERT_ENABLED.store(enabled, Ordering::Relaxed);
}

pub(crate) fn host_ram_cache_enabled() -> bool {
    pinned_sources_installed()
        || PRELOADED.load(Ordering::Relaxed)
        || (host_ram_cache().max_bytes > 0 && DECODE_INSERT_ENABLED.load(Ordering::Relaxed))
}

pub(crate) fn cached_span(source: &[u8]) -> Option<&'static [u8]> {
    host_ram_cache().get_or_insert(source)
}

pub(crate) fn cached_contiguous(ranges: &[&[u8]]) -> Option<&'static [u8]> {
    host_ram_cache().get_or_insert_contiguous(ranges)
}

/// Indices refer to the proven wave spans, in increasing order. The open file
/// is retained by the model, so replacement of a pathname cannot change its source.
pub(crate) struct FileSpan<'a> {
    pub index: usize,
    pub file: &'a File,
    pub offset: u64,
}

#[cfg(unix)]
pub(super) fn gather_file_bytes(
    pool: &ThreadPool,
    dst: &mut [u8],
    spans: &[&[u8]],
    files: &[FileSpan<'_>],
) -> Result<(), String> {
    use std::{os::unix::fs::FileExt, sync::Mutex};

    let total = spans.iter().try_fold(0usize, |n, s| n.checked_add(s.len()));
    if total != Some(dst.len())
        || dst.is_empty()
        || files.last().is_none_or(|f| f.index >= spans.len())
        || files.windows(2).any(|f| f[0].index >= f[1].index)
    {
        return Err("invalid file-backed expert gather layout".into());
    }
    let chunk = dst
        .len()
        .div_ceil(pool.current_num_threads())
        .next_multiple_of(64);
    let failure = Mutex::new(None);
    pool.in_place_scope(|scope| {
        let mut remaining = dst;
        let mut files = files.iter().peekable();
        for (i, &source) in spans.iter().enumerate() {
            let (output, tail) = remaining.split_at_mut(source.len());
            remaining = tail;
            if let Some(f) = files.next_if(|f| f.index == i) {
                let failure = &failure;
                scope.spawn(move |_| {
                    if let Err(err) = f.file.read_exact_at(output, f.offset) {
                        failure.lock().unwrap().get_or_insert_with(|| {
                            format!(
                                "read expert backing at {} ({} bytes): {err}",
                                f.offset,
                                output.len()
                            )
                        });
                    }
                });
            } else {
                for (part, dest) in output.chunks_mut(chunk).enumerate() {
                    let start = part * chunk;
                    let input = &source[start..start + dest.len()];
                    scope.spawn(move |_| {
                        copy_bytes::<false>(dest, input);
                        publish_stores();
                    });
                }
            }
        }
    });
    failure.into_inner().unwrap().map_or(Ok(()), Err)
}

fn publish_stores() {
    #[cfg(target_arch = "x86_64")]
    // Every worker fences its own non-temporal stores before publishing a filled buffer.
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
}

#[cfg(all(test, unix))]
mod file_tests {
    use super::*;
    use std::os::unix::fs::FileExt;

    #[test]
    fn reads_the_open_extent_between_unaligned_memory_spans_and_propagates_short_reads() {
        let pool = rayon_core::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let file = File::open(std::env::current_exe().unwrap()).unwrap();
        let mut expected = vec![0; 8331];
        file.read_exact_at(&mut expected, 13).unwrap();
        let input = [&b"start"[..], &expected, &b"end"[..]];
        let mut dest = vec![0xa5; 2 + expected.len() + 8];
        let out = &mut dest[1..expected.len() + 9];
        gather_file_bytes(
            &pool,
            out,
            &input,
            &[FileSpan {
                index: 1,
                file: &file,
                offset: 13,
            }],
        )
        .unwrap();
        assert_eq!(*out, input.concat());
        let at_eof = file.metadata().unwrap().len();
        assert!(
            gather_file_bytes(
                &pool,
                out,
                &input,
                &[FileSpan {
                    index: 1,
                    file: &file,
                    offset: at_eof
                }]
            )
            .is_err()
        );
        assert!(
            gather_file_bytes(
                &pool,
                out,
                &input,
                &[FileSpan {
                    index: 3,
                    file: &file,
                    offset: 0
                }]
            )
            .is_err()
        );
        assert_eq!((dest[0], dest[dest.len() - 1]), (0xa5, 0xa5));
    }
}

pub(super) fn gather_bytes<const UNROLL: bool>(
    pool: &ThreadPool,
    dst: &mut [u8],
    spans: &[&[u8]],
) -> Result<(), String> {
    let total = spans.iter().try_fold(0usize, |n, s| n.checked_add(s.len()));
    if total != Some(dst.len()) || dst.is_empty() {
        return Err("expert spans differ from the pinned payload".into());
    }
    let cache = host_ram_cache();
    let resolved: Vec<&[u8]> = if cache.max_bytes > 0 {
        spans
            .iter()
            .map(|&s| cache.get_or_insert(s).unwrap_or(s))
            .collect()
    } else {
        spans.to_vec()
    };
    let resolved_slice = resolved.as_slice();
    let chunk_bytes = dst
        .len()
        .div_ceil(pool.current_num_threads())
        .next_multiple_of(64);
    pool.in_place_scope(|scope| {
        for (index, dest) in dst.chunks_mut(chunk_bytes).enumerate() {
            scope.spawn(move |_| {
                let start = index * chunk_bytes;
                let end = start + dest.len();
                let mut pos = 0;
                for source in resolved_slice {
                    let next = pos + source.len();
                    let lo = start.max(pos);
                    let hi = end.min(next);
                    if lo < hi {
                        copy_bytes::<UNROLL>(
                            &mut dest[lo - start..hi - start],
                            &source[lo - pos..hi - pos],
                        );
                    }
                    pos = next;
                    if pos >= end {
                        break;
                    }
                }
                publish_stores();
            });
        }
    });
    Ok(())
}

fn copy_bytes<const UNROLL: bool>(dst: &mut [u8], src: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 4096 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime feature test above, equal sized nonoverlapping ranges, and
        // the worker fences before exposing the filled destination to the uploader.
        unsafe { stream_copy::<UNROLL>(dst, src) };
        return;
    }
    dst.copy_from_slice(src);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream_copy<const UNROLL: bool>(dst: &mut [u8], src: &[u8]) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_stream_si256};
    let head = dst.as_ptr().align_offset(64).min(dst.len());
    dst[..head].copy_from_slice(&src[..head]);
    let limit = head + (dst.len() - head) / 64 * 64;
    let mut start = head;
    if UNROLL {
        let block_end = head + (limit - head) / 256 * 256;
        for base in (head..block_end).step_by(256) {
            for lane in 0..8 {
                let i = base + lane * 32;
                unsafe {
                    let v = _mm256_loadu_si256(src.as_ptr().add(i).cast());
                    _mm256_stream_si256(dst.as_mut_ptr().add(i).cast(), v);
                }
            }
        }
        start = block_end;
    }
    for i in (start..limit).step_by(32) {
        unsafe {
            let v = _mm256_loadu_si256(src.as_ptr().add(i).cast());
            _mm256_stream_si256(dst.as_mut_ptr().add(i).cast(), v);
        }
    }
    dst[limit..].copy_from_slice(&src[limit..]);
}
