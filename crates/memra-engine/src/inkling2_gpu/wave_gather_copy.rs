use rayon_core::ThreadPool;
use std::fs::File;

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
                for source in spans {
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
