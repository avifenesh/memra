//! Page-lock expert sources in place so routed uploads DMA straight from the model mapping.
//! Experts that live on tmpfs (/dev/shm) cost no extra host memory once locked; file-backed
//! experts are locked hottest-first up to a byte budget, the cold tail stays pageable.
use super::exl3;
use cudarc::driver::{CudaContext, sys};
use memra_gguf::model_packs::inkling2::exl3::Exl3TextWeights;
use std::sync::Arc;
use std::time::Instant;

pub struct PinReport {
    pub tmpfs_bytes: usize,
    pub file_bytes: usize,
    pub regions: usize,
    pub experts: usize,
    pub unpinned_experts: usize,
    pub unpinned_bytes: usize,
    pub seconds: f64,
}

#[cfg(target_os = "linux")]
fn on_tmpfs_path(path: &str) -> bool {
    const TMPFS_MAGIC: i64 = 0x0102_1994;
    let Ok(c) = std::ffi::CString::new(path) else {
        return false;
    };
    let mut st: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: valid C string and a zeroed out-parameter.
    unsafe { libc::statfs(c.as_ptr(), &mut st) == 0 && st.f_type as i64 == TMPFS_MAGIC }
}
#[cfg(not(target_os = "linux"))]
fn on_tmpfs_path(_: &str) -> bool {
    false
}

fn tmpfs_maps() -> Vec<(usize, usize)> {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    maps.lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let span = fields.next()?;
            let path = fields.nth(4)?;
            if !path.ends_with(".safetensors")
                || !(path.starts_with("/dev/shm/") || on_tmpfs_path(path))
            {
                return None;
            }
            let (a, b) = span.split_once('-')?;
            Some((
                usize::from_str_radix(a, 16).ok()?,
                usize::from_str_radix(b, 16).ok()?,
            ))
        })
        .collect()
}

fn priority_scores(layers: usize, width: usize) -> Result<Option<Vec<f64>>, String> {
    let Some(path) = std::env::var_os("MEMRA_INKLING_PIN_PRIORITY_FILE") else {
        return Ok(None);
    };
    let text =
        std::fs::read_to_string(&path).map_err(|e| format!("read pin priority file: {e}"))?;
    let spec: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("parse pin priority file: {e}"))?;
    let rows = spec["counts"]
        .as_array()
        .filter(|r| r.len() == layers)
        .ok_or("pin priority file needs counts[layer][expert] for every layer")?;
    let mut scores = Vec::with_capacity(layers * width);
    for row in rows {
        let row = row
            .as_array()
            .filter(|r| r.len() == width)
            .ok_or("pin priority row width differs from the expert bank")?;
        for v in row {
            scores.push(v.as_f64().ok_or("pin priority values must be numbers")?);
        }
    }
    Ok(Some(scores))
}

/// Drop every disk-backed shard page this process touched (gVisor keeps them resident).
pub fn release_file_pages() -> usize {
    let mut released = 0usize;
    #[cfg(target_os = "linux")]
    for m in file_maps() {
        if m.path.starts_with("/dev/shm/") || on_tmpfs_path(&m.path) {
            continue;
        }
        // SAFETY: whole read-only shared VMA of a model shard; data is re-read on demand.
        unsafe {
            libc::madvise(
                m.start as *mut libc::c_void,
                m.end - m.start,
                libc::MADV_DONTNEED,
            )
        };
        released += m.end - m.start;
    }
    released
}

pub fn configured(
    ctx: &Arc<CudaContext>,
    weights: &Exl3TextWeights<'_>,
) -> Result<Option<PinReport>, String> {
    let Ok(gib) = std::env::var("MEMRA_INKLING_PIN_HOST_GIB") else {
        return Ok(None);
    };
    let gib: f64 = gib
        .parse()
        .map_err(|_| "invalid MEMRA_INKLING_PIN_HOST_GIB")?;
    if !gib.is_finite() || gib < 0.0 {
        return Err("invalid MEMRA_INKLING_PIN_HOST_GIB".into());
    }
    let budget = (gib * (1u64 << 30) as f64) as usize;
    // Device uploads read the shards through the mapping; free those pages before pinning.
    release_file_pages();
    let threads: usize = std::env::var("MEMRA_INKLING_PIN_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(16);
    let start = Instant::now();
    let layers = weights.experts.len();
    let width = weights.experts.first().map_or(0, Vec::len);
    let scores = priority_scores(layers, width)?;
    // Whole tmpfs mappings are locked in place: no page is shared with pageable data.
    let mut shm = tmpfs_maps();
    shm.sort_unstable();
    let on_tmpfs = |p: usize| shm.iter().any(|&(s, e)| p >= s && p < e);
    ctx.bind_to_thread()
        .map_err(|e| format!("bind pin context: {e:?}"))?;
    for &(lo, hi) in &shm {
        // SAFETY: whole live read-only VMAs of the model's tmpfs shards.
        let rc = unsafe {
            sys::cuMemHostRegister_v2(lo as *mut _, hi - lo, sys::CU_MEMHOSTREGISTER_READ_ONLY)
        };
        rc.result()
            .map_err(|e| format!("lock tmpfs shard {lo:#x}+{}: {e:?}", hi - lo))?;
    }
    super::wave_gather::install_pinned_sources(shm.clone())?;
    // File-backed experts: copy hottest-first into pinned slabs up to the budget.
    let mut candidates = Vec::new();
    let (mut tmpfs_bytes, mut unpinned_experts, mut unpinned_bytes) = (0usize, 0usize, 0usize);
    for (l, layer) in weights.experts.iter().enumerate() {
        for (e, expert) in layer.iter().enumerate() {
            let Some(spans) = exl3::gather_sources(expert) else {
                unpinned_experts += 1;
                continue;
            };
            let bytes: usize = spans.iter().map(|s| s.len()).sum();
            if spans.iter().all(|s| on_tmpfs(s.as_ptr() as usize)) {
                tmpfs_bytes += bytes;
                continue;
            }
            let score = scores.as_ref().map_or(0.0, |s| s[l * width + e]);
            if score < 0.0 {
                // Statically resident in VRAM: no host copy.
                continue;
            }
            candidates.push((score, bytes, spans));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut chosen = Vec::new();
    let mut file_bytes = 0usize;
    for (_, bytes, spans) in candidates {
        if file_bytes + bytes <= budget {
            file_bytes += bytes;
            chosen.push(spans);
        } else {
            unpinned_experts += 1;
            unpinned_bytes += bytes;
        }
    }
    let experts = chosen.len();
    preload_direct(&chosen, threads)?;
    Ok(Some(PinReport {
        tmpfs_bytes,
        file_bytes,
        regions: shm.len(),
        experts,
        unpinned_experts,
        unpinned_bytes,
        seconds: start.elapsed().as_secs_f64(),
    }))
}

struct FileMap {
    start: usize,
    end: usize,
    offset: u64,
    path: String,
}

fn file_maps() -> Vec<FileMap> {
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return Vec::new();
    };
    let mut out: Vec<FileMap> = maps
        .lines()
        .filter_map(|line| {
            let mut f = line.split_whitespace();
            let span = f.next()?;
            let _perms = f.next()?;
            let offset = u64::from_str_radix(f.next()?, 16).ok()?;
            let _dev = f.next()?;
            let _inode = f.next()?;
            let path = f.next()?;
            if !path.ends_with(".safetensors") {
                return None;
            }
            let (a, b) = span.split_once('-')?;
            Some(FileMap {
                start: usize::from_str_radix(a, 16).ok()?,
                end: usize::from_str_radix(b, 16).ok()?,
                offset,
                path: path.to_string(),
            })
        })
        .collect();
    out.sort_by_key(|m| m.start);
    out
}

/// Read every chosen expert straight from its shard with O_DIRECT into pinned slabs, so the
/// file bytes never sit in the page cache next to their pinned copy.
#[cfg(target_os = "linux")]
fn preload_direct(chosen: &[&[&[u8]]], threads: usize) -> Result<(), String> {
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    const ALIGN: u64 = 4096;
    const WINDOW: u64 = 64 << 20;
    const GAP: u64 = 1 << 20;
    let maps = file_maps();
    let locate = |p: usize| -> Option<(usize, u64)> {
        let i = maps.partition_point(|m| m.start <= p).checked_sub(1)?;
        let m = &maps[i];
        (p < m.end).then(|| (i, m.offset + (p - m.start) as u64))
    };
    // Destination per expert, then one piece per span: (file index, file offset, len, dst ptr).
    let mut pieces: Vec<(usize, u64, usize, usize)> = Vec::new();
    let mut publish = Vec::with_capacity(chosen.len());
    for spans in chosen {
        let total: usize = spans.iter().map(|s| s.len()).sum();
        let dst = super::wave_gather::alloc_pinned(total)
            .ok_or("pinned host allocation failed during expert preload")?;
        let base = dst.as_mut_ptr() as usize;
        let _ = dst;
        let mut pos = 0usize;
        for s in spans.iter() {
            let (file, off) =
                locate(s.as_ptr() as usize).ok_or("expert span outside any shard mapping")?;
            pieces.push((file, off, s.len(), base + pos));
            pos += s.len();
        }
        publish.push((*spans, base, total));
    }
    pieces.sort_unstable_by_key(|p| (p.0, p.1));
    // Merge pieces into aligned read windows.
    let mut windows: Vec<(usize, u64, u64, std::ops::Range<usize>)> = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let (file, first, _, _) = pieces[i];
        let lo = first / ALIGN * ALIGN;
        let mut hi = first + pieces[i].2 as u64;
        let mut j = i + 1;
        while j < pieces.len()
            && pieces[j].0 == file
            && pieces[j].1 <= hi + GAP
            && pieces[j].1 + pieces[j].2 as u64 - lo <= WINDOW
        {
            hi = hi.max(pieces[j].1 + pieces[j].2 as u64);
            j += 1;
        }
        windows.push((file, lo, hi.next_multiple_of(ALIGN), i..j));
        i = j;
    }
    let mut files = Vec::with_capacity(maps.len());
    for m in &maps {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(&m.path)
            .or_else(|_| std::fs::File::open(&m.path))
            .map_err(|e| format!("open shard {}: {e}", m.path))?;
        files.push(f);
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failure = std::sync::Mutex::new(None::<String>);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let layout = std::alloc::Layout::from_size_align(
                    (WINDOW + 2 * ALIGN) as usize + (2 << 20),
                    ALIGN as usize,
                )
                .unwrap();
                // SAFETY: nonzero size; freed below.
                let raw = unsafe { std::alloc::alloc(layout) };
                if raw.is_null() {
                    failure
                        .lock()
                        .unwrap()
                        .get_or_insert("preload buffer allocation failed".into());
                    return;
                }
                let buf = unsafe { std::slice::from_raw_parts_mut(raw, layout.size()) };
                loop {
                    let w = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((file, lo, hi, range)) = windows.get(w) else {
                        break;
                    };
                    let len = (hi - lo) as usize;
                    let mut done = 0usize;
                    while done < len {
                        match files[*file].read_at(&mut buf[done..len], lo + done as u64) {
                            Ok(0) => break,
                            Ok(n) => done += n,
                            Err(e) => {
                                failure
                                    .lock()
                                    .unwrap()
                                    .get_or_insert(format!("O_DIRECT read: {e}"));
                                break;
                            }
                        }
                    }
                    for &(_, off, n, dst) in &pieces[range.clone()] {
                        let at = (off - lo) as usize;
                        if at + n > done {
                            failure
                                .lock()
                                .unwrap()
                                .get_or_insert("short shard read".into());
                            break;
                        }
                        // SAFETY: dst points into a pinned slab reserved for exactly this span.
                        unsafe {
                            std::ptr::copy_nonoverlapping(buf.as_ptr().add(at), dst as *mut u8, n)
                        };
                    }
                }
                unsafe { std::alloc::dealloc(raw, layout) };
            });
        }
    });
    if let Some(e) = failure.into_inner().unwrap() {
        return Err(e);
    }
    for (spans, base, total) in publish {
        // SAFETY: the pinned slab bytes were filled above and live for the process.
        let whole: &'static [u8] = unsafe { std::slice::from_raw_parts(base as *const u8, total) };
        super::wave_gather::publish_expert(spans, whole);
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn preload_direct(chosen: &[&[&[u8]]], _threads: usize) -> Result<(), String> {
    for spans in chosen {
        super::wave_gather::preload_expert(spans).ok_or("pinned preload failed")?;
    }
    Ok(())
}

struct DirectFiles {
    maps: Vec<FileMap>,
    files: Vec<Option<std::fs::File>>,
}

fn direct_files() -> Option<&'static DirectFiles> {
    static FILES: std::sync::OnceLock<Option<DirectFiles>> = std::sync::OnceLock::new();
    FILES
        .get_or_init(|| {
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::fs::OpenOptionsExt;
                let maps = file_maps();
                let files = maps
                    .iter()
                    .map(|m| {
                        (!(m.path.starts_with("/dev/shm/") || on_tmpfs_path(&m.path)))
                            .then(|| {
                                std::fs::OpenOptions::new()
                                    .read(true)
                                    .custom_flags(libc::O_DIRECT)
                                    .open(&m.path)
                                    .ok()
                            })
                            .flatten()
                    })
                    .collect();
                Some(DirectFiles { maps, files })
            }
            #[cfg(not(target_os = "linux"))]
            None
        })
        .as_ref()
}

/// Read pageable model spans straight from their shard files with O_DIRECT (parallel aligned
/// windows) into dst, in span order. Returns false when a span is not file-backed here.
#[cfg(target_os = "linux")]
pub(crate) fn read_spans_direct(spans: &[&[u8]], dst: &mut [u8], threads: usize) -> bool {
    use std::os::unix::fs::FileExt;
    const ALIGN: u64 = 4096;
    const GAP: u64 = 1 << 20;
    const WINDOW: u64 = 32 << 20;
    let Some(df) = direct_files() else {
        return false;
    };
    let mut pieces = Vec::with_capacity(spans.len());
    let mut at = 0usize;
    for s in spans {
        let p = s.as_ptr() as usize;
        let Some(i) = df.maps.partition_point(|m| m.start <= p).checked_sub(1) else {
            return false;
        };
        let m = &df.maps[i];
        if p + s.len() > m.end || df.files[i].is_none() {
            return false;
        }
        pieces.push((i, m.offset + (p - m.start) as u64, s.len(), at));
        at += s.len();
    }
    if at != dst.len() {
        return false;
    }
    let mut order: Vec<usize> = (0..pieces.len()).collect();
    order.sort_unstable_by_key(|&k| (pieces[k].0, pieces[k].1));
    let mut windows: Vec<(usize, u64, u64, Vec<usize>)> = Vec::new();
    for &k in &order {
        let (f, off, len, _) = pieces[k];
        if let Some(w) = windows.last_mut()
            && w.0 == f
            && off <= w.2 + GAP
            && off + len as u64 - w.1 <= WINDOW
        {
            w.2 = w.2.max(off + len as u64);
            w.3.push(k);
            continue;
        }
        windows.push((f, off / ALIGN * ALIGN, off + len as u64, vec![k]));
    }
    let dst_addr = dst.as_mut_ptr() as usize;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let ok = std::sync::atomic::AtomicBool::new(true);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(windows.len()).max(1) {
            scope.spawn(|| {
                let layout = std::alloc::Layout::from_size_align(
                    (WINDOW + 4 * ALIGN) as usize + GAP as usize,
                    ALIGN as usize,
                )
                .unwrap();
                // SAFETY: nonzero size, freed below.
                let raw = unsafe { std::alloc::alloc(layout) };
                if raw.is_null() {
                    ok.store(false, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                let buf = unsafe { std::slice::from_raw_parts_mut(raw, layout.size()) };
                loop {
                    let w = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((f, lo, hi, members)) = windows.get(w) else {
                        break;
                    };
                    let len = (hi.next_multiple_of(ALIGN) - lo) as usize;
                    let file = df.files[*f].as_ref().unwrap();
                    let mut done = 0usize;
                    while done < len {
                        match file.read_at(&mut buf[done..len], lo + done as u64) {
                            Ok(0) => break,
                            Ok(n) => done += n,
                            Err(_) => break,
                        }
                    }
                    for &k in members {
                        let (_, off, n, d) = pieces[k];
                        let s = (off - lo) as usize;
                        if s + n > done {
                            ok.store(false, std::sync::atomic::Ordering::Relaxed);
                            break;
                        }
                        // SAFETY: each piece owns a disjoint dst range.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                buf.as_ptr().add(s),
                                (dst_addr + d) as *mut u8,
                                n,
                            )
                        };
                    }
                }
                unsafe { std::alloc::dealloc(raw, layout) };
            });
        }
    });
    ok.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn read_spans_direct(_: &[&[u8]], _: &mut [u8], _: usize) -> bool {
    false
}
