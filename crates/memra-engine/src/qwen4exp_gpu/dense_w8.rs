//! One-stream, one-model probe for W8A8 projections in an EXL3 target.
//! Leave the global lazy-twin seam off: it would also encode the drafter.
use super::*;

#[derive(Default)]
pub(super) struct Owner {
    keys: Vec<u64>,
    windows: usize,
    source: usize,
    freed: usize,
}

impl Owner {
    pub(super) fn replace(
        &mut self,
        e: &Engine,
        slot: &mut Option<CudaSlice<u8>>,
        width: usize,
        windows: &[usize],
    ) -> Res<usize> {
        let bytes = slot.as_ref().ok_or("missing EXL3 dense BF16 twin")?.len();
        let freed = w8_make_resident(e, slot, width, windows)?;
        if freed == 0 {
            return Err("EXL3 dense W8 window did not convert".into());
        }
        let key = slot.as_ref().unwrap().device_ptr(&e.gpu.stream()).0;
        self.keys.push(key);
        self.windows += windows.len().max(1);
        self.source += bytes;
        self.freed += freed;
        Ok(freed)
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        let mut table = w8_twins().lock().unwrap_or_else(|p| p.into_inner());
        for key in &self.keys {
            table.remove(key);
        }
    }
}

struct Counts {
    calls: usize,
    // Windows per input width, with slot 0 reserved for BF16 rebuilds.
    windows: [usize; PFGEMM_MIN_T],
}

impl Default for Counts {
    fn default() -> Self {
        Self {
            calls: 0,
            windows: [0; PFGEMM_MIN_T],
        }
    }
}

thread_local! {
    static COUNTS: std::cell::RefCell<Option<Counts>> = const { std::cell::RefCell::new(None) };
}

#[inline]
pub(super) fn launched(t: usize, windows: usize) {
    COUNTS.with_borrow_mut(|c| {
        if let Some(x) = c {
            x.windows[t] += windows;
            x.calls += 1;
        }
    });
}

#[inline]
pub(super) fn unpacked() {
    COUNTS.with_borrow_mut(|c| {
        if let Some(x) = c {
            x.windows[0] += 1;
        }
    });
}

impl Qwen4ExpGpu {
    /// Consume the model so even a mid-conversion allocation error cannot
    /// leave a caller with a partially converted target. Use only at load,
    /// before any state, graph, or drafter is attached.
    pub fn with_exl3_dense_w8(mut self, e: &Engine) -> Res<Self> {
        if !cfg!(memra_ada_mma)
            || self.exl3_head.is_none()
            || self.dense_w8.is_some()
            || self.mtp_dev1.is_some()
            || self.draft_trim.is_some()
            || self.draft_trim_parked.is_some()
            || trunk_w8_on()
            || decode_graphs_on()
            || !trunk_bf16_on()
            || !micro_shexp_on()
            || !proj_stack_on()
            || !verify_mt_on()
            || !w8t_on()
            || (self.layers.len(), self.hidden, self.streams) != (40, 2048, 4)
            || !w8_twins()
                .lock()
                .map_err(|_| "poisoned W8 registry")?
                .is_empty()
        {
            return Err(
                "dense W8 requires an isolated Ada EXL3 BF16 target with graphs and lazy twins off"
                    .into(),
            );
        }
        let mut owner = Owner::default();
        let freed = self.convert_dense_windows(e, Some(&mut owner))?;
        if owner.keys.len() != 160
            || owner.windows != 310
            || freed != owner.freed
            || owner.source - freed != owner.source / 64 * 34 + 256 * owner.keys.len()
        {
            return Err("incomplete EXL3 dense W8 residency".into());
        }
        self.dense_w8 = Some(owner);
        COUNTS.with_borrow_mut(|c| *c = Some(Counts::default()));
        Ok(self)
    }

    /// Drain the calling thread's launch counters after each timed request.
    pub fn dense_w8_sample(&self) -> Option<serde_json::Value> {
        let owner = self.dense_w8.as_ref()?;
        let counts = COUNTS.with_borrow_mut(|c| c.replace(Counts::default()))?;
        Some(serde_json::json!({
            "slabs":owner.keys.len(), "windows":owner.windows,
            "bf16_bytes":owner.source, "freed_bytes":owner.freed,
            "lazy_bytes":trunk_w8_bytes(), "packed_calls":counts.calls,
            "rebuilt_windows":counts.windows[0], "packed_windows":&counts.windows[1..],
        }))
    }
}
