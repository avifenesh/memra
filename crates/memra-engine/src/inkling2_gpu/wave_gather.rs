//! Gather one cold-expert wave into an event-fenced host slot before its single H2D.
use super::{registered_wave, wave_copy};
use crate::PinnedHostBuf;
use cudarc::driver::{CudaEvent, CudaStream, CudaViewMut, DevicePtrMut};
use rayon_core::ThreadPool;
use std::{sync::Arc, time::Instant};

pub(super) const MAX_SLOT_BYTES: usize = 64 << 20;
#[path = "wave_gather_copy.rs"]
mod copy;
pub(super) use copy::FileSpan;
use copy::gather_bytes;
pub(crate) use copy::{
    alloc_pinned, cached_contiguous, cached_span, host_ram_cache_enabled, install_pinned_sources,
    preload_expert, publish_expert, release_span, set_ram_cache_insert,
};

#[path = "wave_gather_pool.rs"]
mod workers;

struct Slot {
    buffer: Option<PinnedHostBuf>,
    stream: Arc<CudaStream>,
    copied: CudaEvent,
    need_stream_fence: bool,
}

fn pinned_bytes(
    buffer: &mut Option<PinnedHostBuf>,
    len: usize,
    capacity: usize,
) -> Result<&mut [u8], String> {
    if len > capacity || capacity > MAX_SLOT_BYTES {
        return Err("invalid pinned expert wave length".into());
    }
    if len > 0 && buffer.as_ref().is_none_or(|b| b.len() < len) {
        *buffer = Some(
            PinnedHostBuf::new(capacity).map_err(|e| format!("reserve pinned expert wave: {e}"))?,
        );
    }
    Ok(buffer
        .as_mut()
        .map_or(&mut [][..], |b| &mut b.as_mut_slice()[..len]))
}

impl Slot {
    fn record(&mut self) -> Result<(), String> {
        self.copied
            .record(&self.stream)
            .map_err(|e| format!("record expert DMA: {e:?}"))?;
        self.need_stream_fence = false;
        Ok(())
    }

    fn wait(&self) -> Result<(), String> {
        if self.need_stream_fence {
            self.stream.synchronize()
        } else {
            self.copied.synchronize()
        }
        .map_err(|e| format!("retire pinned expert wave: {e:?}"))
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // A failed event record can leave an untracked DMA. Retain the allocation if
        // even draining its owning stream fails, rather than free an in-use address.
        if self.buffer.is_some() && self.wait().is_err() && self.stream.synchronize().is_err() {
            std::mem::forget(self.buffer.take());
        }
    }
}

pub(super) struct Gather {
    pool: ThreadPool,
    slots: [Slot; 2],
    next: usize,
}

pub(super) struct Stats {
    pub(super) wait_ns: u64,
    pub(super) prepare_ns: u64,
    pub(super) direct_bytes: u64,
    pub(super) ranges: u64,
    pub(super) submissions: u64,
}

impl Gather {
    pub(super) fn new(stream: &Arc<CudaStream>) -> Result<Self, String> {
        let slot = || {
            Ok::<_, String>(Slot {
                buffer: None,
                stream: Arc::clone(stream),
                copied: stream
                    .context()
                    .new_event(None)
                    .map_err(|e| format!("expert DMA event: {e:?}"))?,
                need_stream_fence: false,
            })
        };
        let cpu_setting = match std::env::var("MEMRA_INKLING_EXL3_GATHER_CPUS") {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => return Err(format!("read expert gather CPU list: {e}")),
        };
        let pool = workers::new_pool(cpu_setting.as_deref())?;
        Ok(Self {
            pool,
            slots: [slot()?, slot()?],
            next: 0,
        })
    }

    pub(super) fn submit(
        &mut self,
        spans: &[&[u8]],
        payload: usize,
        bank: &mut CudaViewMut<'_, u8>,
        block_copy: bool,
        files: &[FileSpan<'_>],
        registration: Option<(&registered_wave::Pages, bool)>,
    ) -> Result<Stats, String> {
        let capacity = bank.len().min(MAX_SLOT_BYTES);
        let mut target = bank
            .try_slice_mut(..payload)
            .ok_or("expert gather exceeds device bank")?;
        if payload == 0 || payload > capacity {
            return Err("invalid pinned expert wave length".into());
        }
        // Direct DMA only when every span already sits in page-locked memory; any
        // pageable span (an unpinned cold expert) takes the staged gather below.
        let resolvable =
            files.is_empty() && registration.is_none() && copy::host_ram_cache_enabled();
        let resolved: Vec<Option<&[u8]>> = if resolvable {
            spans.iter().map(|&s| copy::cached_span(s)).collect()
        } else {
            Vec::new()
        };
        let direct: Option<Vec<&[u8]>> = (resolvable && resolved.iter().all(Option::is_some))
            .then(|| resolved.iter().map(|s| s.unwrap()).collect());
        if resolvable && direct.is_none() && wave_copy::available() {
            // Mixed wave: pinned spans DMA in place; only pageable spans pass through the slot.
            let pageable: Vec<&[u8]> = spans
                .iter()
                .zip(&resolved)
                .filter_map(|(&s, r)| r.is_none().then_some(s))
                .collect();
            let staged_len: usize = pageable.iter().map(|s| s.len()).sum();
            let slot = &mut self.slots[self.next];
            let start = Instant::now();
            slot.wait()?;
            slot.need_stream_fence = false;
            let available = Instant::now();
            let bytes = pinned_bytes(&mut slot.buffer, staged_len, capacity)?;
            if !super::pinned_sources::read_spans_direct(&pageable, bytes, 16) {
                gather_bytes::<false>(&self.pool, bytes, &pageable)?;
                for &span in &pageable {
                    copy::release_span(span);
                }
            }
            let ready = Instant::now();
            {
                let stream = &slot.stream;
                let (base, _guard) = target.device_ptr_mut(stream);
                let mut batch = wave_copy::Batch::new(base, payload, spans.len());
                let (mut pos, mut off) = (0usize, 0usize);
                for (&span, r) in spans.iter().zip(&resolved) {
                    let src: &[u8] = match r {
                        Some(p) => p,
                        None => {
                            let s = &bytes[off..off + span.len()];
                            off += span.len();
                            s
                        }
                    };
                    pos = batch.push(src, pos)?;
                }
                // The slot is event-fenced below; pinned sources live for the process.
                unsafe { batch.submit(stream)? };
            }
            slot.need_stream_fence = true;
            slot.record()?;
            self.next ^= 1;
            return Ok(Stats {
                wait_ns: (available - start).as_nanos() as u64,
                prepare_ns: (ready - available).as_nanos() as u64,
                direct_bytes: (payload - staged_len) as u64,
                ranges: spans.len() as u64,
                submissions: 1,
            });
        }
        if let Some(direct) = direct {
            let slot = &self.slots[self.next];
            if wave_copy::available() && spans.len() > 1 {
                let (base, _guard) = target.device_ptr_mut(&slot.stream);
                let mut batch = wave_copy::Batch::new(base, payload, spans.len());
                let mut pos = 0usize;
                for &src in &direct {
                    pos = batch.push(src, pos)?;
                }
                unsafe { batch.submit(&slot.stream)? };
                return Ok(Stats {
                    wait_ns: 0,
                    prepare_ns: 0,
                    direct_bytes: payload as u64,
                    ranges: spans.len() as u64,
                    submissions: 1,
                });
            }
            let mut pos = 0usize;
            for &src in &direct {
                let end = pos + src.len();
                let mut sub = target
                    .try_slice_mut(pos..end)
                    .ok_or("direct wave span exceeds bank")?;
                slot.stream
                    .memcpy_htod(src, &mut sub)
                    .map_err(|e| format!("upload direct pinned wave span: {e:?}"))?;
                pos = end;
            }
            return Ok(Stats {
                wait_ns: 0,
                prepare_ns: 0,
                direct_bytes: payload as u64,
                ranges: spans.len() as u64,
                submissions: spans.len() as u64,
            });
        }
        let slot = &mut self.slots[self.next];
        let start = Instant::now();
        slot.wait()?;
        slot.need_stream_fence = false;
        let available = Instant::now();
        let mixed = registration
            .map(|(pages, batch)| {
                registered_wave::Wave::new(pages, spans, payload).map(|plan| (plan, pages, batch))
            })
            .transpose()?;
        let (staged, staged_len) = mixed.as_ref().map_or((spans, payload), |(p, _, _)| {
            (p.staged.as_slice(), p.staged_len)
        });
        let bytes = pinned_bytes(&mut slot.buffer, staged_len, capacity)?;
        if !files.is_empty() {
            #[cfg(unix)]
            copy::gather_file_bytes(&self.pool, bytes, spans, files)?;
            #[cfg(not(unix))]
            return Err("file-backed expert gather requires positioned reads".into());
        } else if block_copy {
            gather_bytes::<true>(&self.pool, bytes, staged)?;
        } else if staged_len > 0 {
            gather_bytes::<false>(&self.pool, bytes, staged)?;
        }
        for &span in staged {
            copy::release_span(span);
        }
        let ready = Instant::now();
        // `memcpy_htod` tracks the destination on its stream. Our own event keeps this
        // host slot immutable until the DMA has finished, including on early return.
        slot.need_stream_fence = true;
        let (ranges, submissions) = if let Some((plan, pages, batched)) = &mixed {
            let sources = plan.sources(pages, bytes);
            let count = sources.len();
            if *batched && count > 1 {
                let (base, _guard) = target.device_ptr_mut(&slot.stream);
                let mut batch = wave_copy::Batch::new(base, payload, count);
                let mut pos = 0;
                for source in sources {
                    pos = batch.push(source, pos)?;
                }
                // Registered mappings stay owned by Dev and the compact host slot is event-fenced below.
                unsafe { batch.submit(&slot.stream)? };
                (count, 1)
            } else {
                let mut pos = 0;
                for source in sources {
                    let end = pos + source.len();
                    let mut dest = target
                        .try_slice_mut(pos..end)
                        .ok_or("mixed expert transfer exceeds bank")?;
                    slot.stream
                        .memcpy_htod(source, &mut dest)
                        .map_err(|e| format!("upload mixed expert range: {e:?}"))?;
                    pos = end;
                }
                (count, count)
            }
        } else {
            slot.stream
                .memcpy_htod(&*bytes, &mut target)
                .map_err(|e| format!("upload pinned expert wave: {e:?}"))?;
            (1, 1)
        };
        slot.record()?;
        self.next ^= 1;
        Ok(Stats {
            wait_ns: (available - start).as_nanos() as u64,
            prepare_ns: (ready - available).as_nanos() as u64,
            direct_bytes: (payload - staged_len) as u64,
            ranges: ranges as u64,
            submissions: submissions as u64,
        })
    }

    /// Pack one layer's known retained fills once. The destination callback can
    /// enqueue several DMA operations on this stream before recording one fence.
    pub(super) fn submit_retained(
        &mut self,
        spans: &[&[u8]],
        payload: usize,
        upload: impl FnOnce(&[u8], &Arc<CudaStream>) -> Result<(), String>,
    ) -> Result<(u64, u64), String> {
        let slot = &mut self.slots[self.next];
        let start = Instant::now();
        slot.wait()?;
        slot.need_stream_fence = false;
        let available = Instant::now();
        let bytes = pinned_bytes(&mut slot.buffer, payload, payload)?;
        gather_bytes::<false>(&self.pool, bytes, spans)?;
        let ready = Instant::now();
        slot.need_stream_fence = true;
        upload(bytes, &slot.stream)?;
        slot.record()?;
        self.next ^= 1;
        Ok((
            (available - start).as_nanos() as u64,
            (ready - available).as_nanos() as u64,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA device"]
    fn grouped_retained_dma_survives_partial_submission_and_slot_reuse() {
        let ctx = cudarc::driver::CudaContext::new(0).unwrap();
        let stream = ctx.new_stream().unwrap();
        let mut gather = Gather::new(&stream).unwrap();
        let left_len = 524_327;
        let right_len = 786_469;
        let mut expected = vec![0xa5; 8 * (left_len + right_len + 2)];
        let mut storage = stream.clone_htod(&expected).unwrap();
        for wave in 0..8 {
            let offset = wave * (left_len + right_len + 2);
            let left = vec![wave as u8 + 32; left_len];
            let right = vec![wave as u8 + 96; right_len];
            let spans: [&[u8]; 3] = [&left[..31], &left[31..], &right];
            let result = gather.submit_retained(&spans, left_len + right_len, |packed, upload| {
                let mut first = storage.try_slice_mut(offset..offset + left_len).unwrap();
                upload
                    .memcpy_htod(&packed[..left_len], &mut first)
                    .map_err(|e| format!("{e:?}"))?;
                if wave == 2 {
                    return Err("stop after first DMA".into());
                }
                let second = offset + left_len + 1;
                let mut last = storage.try_slice_mut(second..second + right_len).unwrap();
                upload
                    .memcpy_htod(&packed[left_len..], &mut last)
                    .map_err(|e| format!("{e:?}"))
            });
            expected[offset..offset + left_len].copy_from_slice(&left);
            if wave == 2 {
                assert_eq!(result.unwrap_err(), "stop after first DMA");
                assert!(gather.slots[gather.next].need_stream_fence);
            } else {
                result.unwrap();
                let second = offset + left_len + 1;
                expected[second..second + right_len].copy_from_slice(&right);
            }
        }
        drop(gather);
        assert!(stream.clone_dtoh(&storage).unwrap() == expected);
    }

    #[test]
    fn copies_borrowed_spans_across_worker_and_cache_line_boundaries() {
        let pool = workers::new_pool(None).unwrap();
        let input: Vec<_> = (0..85313).map(|n| (n * 53 + n / 193) as u8).collect();
        let spans = [
            &input[171..178],
            &input[47..8266],
            &input[8..8],
            &input[20001..81008],
        ];
        let expected = spans.concat();
        for offset in [0, 1, 15, 31, 63] {
            for run in [gather_bytes::<false>, gather_bytes::<true>] {
                let mut out = vec![0xa5; expected.len() + offset + 3];
                run(&pool, &mut out[offset..offset + expected.len()], &spans).unwrap();
                assert_eq!(&out[offset..offset + expected.len()], expected);
                assert!(
                    out[..offset]
                        .iter()
                        .chain(&out[offset + expected.len()..])
                        .all(|&b| b == 0xa5)
                );
            }
        }
        assert!(gather_bytes::<false>(&pool, &mut [0; 15], &spans).is_err());
    }
}
