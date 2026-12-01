//! FFI to the MMQ prefill GEMMs (cu/mmq_fp4.cu + cu/mmq_q45k.cu) — vendored floor kernels.
//!
//! NVFP4: the 5150-pp512 kernel from llama.cpp, ggml-decoupled into a static lib with a C-ABI host
//! launcher. The launcher quantizes the f32 activation to block_fp4_mmq internally (llama's 2-level
//! FP8-e8m0/UE4M3 scale = the accurate W4A8-via-FP8 path that fixes memra's W4A4 maxdiff 1.46), then
//! launches the native mxf4nvf4 block-scale tensor-core mma.
//!
//! Q4_K/Q5_K: llama's k-quant int8-MMA MMQ (dequant to int8 at tile-load, q8_1 DS4 activation with
//! the (d, sum) pair that feeds the k-quant min-offset term, shared m16n8k32 s8 mma inner loop).
//! Replaces the hand-rolled qmatvec_gemm k-quant GEMMs that dominate prefill (32% + 28% busy).
//!
//! All dispatched behind MEMRA_MMQ=1. Always built (no external deps) — unlike cutlass_ffi which is
//! MEMRA_CUTLASS-gated.

use crate::Engine;
use cudarc::driver::{CudaSlice, CudaView, DevicePtr, DevicePtrMut};

/// Quantize-once seam state (see `Engine::mmq_act_begin`): window epoch counter, the epoch of
/// the open window (0 = none open) + one cached (epoch, act_ptr, m, in_f, D4 scratch) slot. The
/// slot is read and filled only while a window is open, and drops (freeing the scratch) when
/// that window closes.
static MMQ_ACT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MMQ_ACT_OPEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// kernel-check's override of the v3 F8F4 mainloop route: 0 follows the route, 1 off, 2 on.
static F8F4_V3_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[allow(clippy::type_complexity)]
static MMQ_ACT_SLOT: std::sync::Mutex<Option<(u64, u64, usize, usize, CudaSlice<u8>)>> =
    std::sync::Mutex::new(None);

/// An open quantize-once window (`Engine::mmq_act_begin`). Dropping it closes the window and
/// frees the cached scratch, so no later Q4_0 MMQ call can match a stale (ptr, m, in_f) key.
#[must_use = "the quantize-once window closes when this guard drops"]
pub struct MmqActWindow {
    epoch: u64,
}

impl Drop for MmqActWindow {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        if MMQ_ACT_OPEN
            .compare_exchange(self.epoch, 0, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            *MMQ_ACT_SLOT.lock().unwrap() = None;
        }
    }
}
/// Stream-k fixup scratch (lazy; sized once per process — one slot per SM).
static MMQ_FIXUP_SLOT: std::sync::Mutex<Option<cudarc::driver::CudaSlice<u8>>> =
    std::sync::Mutex::new(None);

/// Model-agnostic expert-major CSR used by grouped projection backends.
///
/// `ex_pairs` is a permutation of pair-major output rows. `pair_tok[pair]` selects the activation
/// row consumed by that pair. Model adapters supply route choices; this type builds, validates,
/// owns, and uploads the expert-major schedule.
pub struct ExpertCsr {
    ex_ids: Vec<i32>,
    ex_off: Vec<i32>,
    ex_pairs: Vec<i32>,
    pair_tok: Vec<i32>,
    n_expert: usize,
    n_tokens: usize,
}

impl ExpertCsr {
    /// Build an expert-major schedule from token-major top-k route choices.
    pub fn from_token_routes(
        n_expert: usize,
        n_tokens: usize,
        experts_per_token: usize,
        selected: &[usize],
    ) -> Result<Self, String> {
        if experts_per_token == 0 {
            return Err("grouped expert CSR experts/token must be nonzero".into());
        }
        let n_pairs = n_tokens
            .checked_mul(experts_per_token)
            .ok_or("grouped expert CSR route count overflow")?;
        if selected.len() != n_pairs {
            return Err(format!(
                "grouped expert CSR selected routes {} != {n_tokens}x{experts_per_token} \
                 ({n_pairs})",
                selected.len()
            ));
        }
        let pair_tok = (0..n_pairs)
            .map(|pair| pair / experts_per_token)
            .collect::<Vec<_>>();
        Self::from_pair_rows(n_expert, n_tokens, selected, &pair_tok)
    }

    /// Build an expert-major schedule with an explicit activation row for every output pair.
    ///
    /// This is used by chained grouped projections: gate/up pairs select token rows, while the
    /// down projection selects the corresponding pair-major activation row.
    pub fn from_pair_rows(
        n_expert: usize,
        n_tokens: usize,
        selected: &[usize],
        pair_tok: &[usize],
    ) -> Result<Self, String> {
        if n_expert == 0 || n_tokens == 0 || selected.is_empty() {
            return Err("grouped expert CSR requires non-empty experts, tokens, and pairs".into());
        }
        if n_expert > i32::MAX as usize
            || n_tokens > i32::MAX as usize
            || selected.len() > i32::MAX as usize
        {
            return Err("grouped expert CSR dimensions exceed the i32 kernel ABI".into());
        }
        if pair_tok.len() != selected.len() {
            return Err(format!(
                "grouped expert CSR pair rows {} != selected routes {}",
                pair_tok.len(),
                selected.len()
            ));
        }

        let mut counts = vec![0usize; n_expert];
        for &expert in selected {
            let count = counts.get_mut(expert).ok_or_else(|| {
                format!("grouped expert CSR expert {expert} outside 0..{n_expert}")
            })?;
            *count += 1;
        }
        if let Some(&token) = pair_tok.iter().find(|&&token| token >= n_tokens) {
            return Err(format!(
                "grouped expert CSR token {token} outside 0..{n_tokens}"
            ));
        }

        let mut prefix = vec![0usize; n_expert + 1];
        for expert in 0..n_expert {
            prefix[expert + 1] = prefix[expert] + counts[expert];
        }
        let mut ex_ids = Vec::with_capacity(n_expert.min(selected.len()));
        let mut ex_off = Vec::with_capacity(ex_ids.capacity() + 1);
        for expert in 0..n_expert {
            if counts[expert] != 0 {
                ex_ids.push(expert as i32);
                ex_off.push(prefix[expert] as i32);
            }
        }
        ex_off.push(selected.len() as i32);

        let mut cursor = prefix[..n_expert].to_vec();
        let mut ex_pairs = vec![0i32; selected.len()];
        for (pair, &expert) in selected.iter().enumerate() {
            ex_pairs[cursor[expert]] = pair as i32;
            cursor[expert] += 1;
        }
        let pair_tok = pair_tok.iter().map(|&token| token as i32).collect();
        Self::from_parts(n_expert, n_tokens, ex_ids, ex_off, ex_pairs, pair_tok)
    }

    fn from_parts(
        n_expert: usize,
        n_tokens: usize,
        ex_ids: Vec<i32>,
        ex_off: Vec<i32>,
        ex_pairs: Vec<i32>,
        pair_tok: Vec<i32>,
    ) -> Result<Self, String> {
        if n_expert == 0
            || n_tokens == 0
            || ex_ids.is_empty()
            || ex_pairs.is_empty()
            || n_expert > i32::MAX as usize
            || n_tokens > i32::MAX as usize
            || ex_pairs.len() > i32::MAX as usize
        {
            return Err("grouped expert CSR requires non-empty experts, tokens, and pairs".into());
        }
        if ex_off.len() != ex_ids.len() + 1 || ex_off.first() != Some(&0) {
            return Err(format!(
                "grouped expert CSR offsets {} != active experts {} + 1 or do not start at zero",
                ex_off.len(),
                ex_ids.len()
            ));
        }
        let n_pairs = i32::try_from(ex_pairs.len())
            .map_err(|_| "grouped expert CSR pair count exceeds i32")?;
        if pair_tok.len() != ex_pairs.len() || ex_off.last().copied() != Some(n_pairs) {
            return Err(format!(
                "grouped expert CSR pair lengths offsets_end={:?} pairs={} pair_tok={}",
                ex_off.last(),
                ex_pairs.len(),
                pair_tok.len()
            ));
        }
        for pair in ex_ids.windows(2) {
            if pair[0] >= pair[1] {
                return Err("grouped expert CSR expert ids must be strictly increasing".into());
            }
        }
        if ex_ids
            .iter()
            .any(|&expert| expert < 0 || expert as usize >= n_expert)
        {
            return Err(format!(
                "grouped expert CSR expert id outside 0..{n_expert}: {ex_ids:?}"
            ));
        }
        let mut seen = vec![false; ex_pairs.len()];
        for &pair in &ex_pairs {
            if pair < 0 || pair as usize >= ex_pairs.len() {
                return Err(format!(
                    "grouped expert CSR pair {pair} outside 0..{}",
                    ex_pairs.len()
                ));
            }
            if std::mem::replace(&mut seen[pair as usize], true) {
                return Err(format!(
                    "grouped expert CSR pair {pair} appears more than once"
                ));
            }
            let token = pair_tok[pair as usize];
            if token < 0 || token as usize >= n_tokens {
                return Err(format!(
                    "grouped expert CSR token {token} outside 0..{n_tokens}"
                ));
            }
        }
        for offsets in ex_off.windows(2) {
            if offsets[0] >= offsets[1] {
                return Err("grouped expert CSR segments must be non-empty and increasing".into());
            }
        }
        Ok(Self {
            ex_ids,
            ex_off,
            ex_pairs,
            pair_tok,
            n_expert,
            n_tokens,
        })
    }

    pub fn upload(&self, engine: &Engine) -> Result<DeviceExpertCsr, Box<dyn std::error::Error>> {
        Ok(DeviceExpertCsr {
            ex_ids: engine.htod_i32(&self.ex_ids)?,
            ex_off: engine.htod_i32(&self.ex_off)?,
            ex_pairs: engine.htod_i32(&self.ex_pairs)?,
            pair_tok: engine.htod_i32(&self.pair_tok)?,
            n_expert: self.n_expert,
            active_experts: self.ex_ids.len(),
            n_tokens: self.n_tokens,
            n_pairs: self.ex_pairs.len(),
            max_tokens: self.n_tokens,
            max_pairs: self.ex_pairs.len(),
        })
    }
}

pub struct DeviceExpertCsr {
    ex_ids: CudaSlice<i32>,
    ex_off: CudaSlice<i32>,
    ex_pairs: CudaSlice<i32>,
    pair_tok: CudaSlice<i32>,
    n_expert: usize,
    active_experts: usize,
    n_tokens: usize,
    n_pairs: usize,
    max_tokens: usize,
    max_pairs: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DeviceExpertCsrCapacity {
    n_expert: usize,
    max_active_experts: usize,
    max_tokens: usize,
    max_pairs: usize,
}

fn validate_device_expert_csr_capacity(
    n_expert: usize,
    max_tokens: usize,
    max_pairs: usize,
) -> Result<DeviceExpertCsrCapacity, String> {
    if n_expert == 0
        || max_tokens == 0
        || max_pairs == 0
        || n_expert > i32::MAX as usize
        || max_tokens > i32::MAX as usize
        || max_pairs > i32::MAX as usize
    {
        return Err(format!(
            "invalid device expert CSR capacity experts={n_expert} tokens={max_tokens} \
             pairs={max_pairs}"
        ));
    }
    Ok(DeviceExpertCsrCapacity {
        n_expert,
        max_active_experts: n_expert.min(max_pairs),
        max_tokens,
        max_pairs,
    })
}

fn validate_device_expert_csr_refresh(
    capacity: DeviceExpertCsrCapacity,
    n_expert: usize,
    active_experts: usize,
    n_tokens: usize,
    n_pairs: usize,
) -> Result<(), String> {
    if n_expert != capacity.n_expert {
        return Err(format!(
            "device expert CSR expert count changed {n_expert} != {}",
            capacity.n_expert
        ));
    }
    if active_experts == 0
        || n_tokens == 0
        || n_pairs == 0
        || active_experts > capacity.max_active_experts
        || n_tokens > capacity.max_tokens
        || n_pairs > capacity.max_pairs
    {
        return Err(format!(
            "device expert CSR active shape experts={active_experts} tokens={n_tokens} \
             pairs={n_pairs} exceeds capacity experts={} tokens={} pairs={}",
            capacity.max_active_experts, capacity.max_tokens, capacity.max_pairs
        ));
    }
    Ok(())
}

impl DeviceExpertCsr {
    /// Allocate stable device storage for schedules up to the supplied logical maxima.
    ///
    /// `refresh` fills prefixes of these buffers. The grouped kernel receives only the active
    /// lengths, so route changes do not change any device pointer or allocate in the hot path.
    pub fn with_capacity(
        engine: &Engine,
        n_expert: usize,
        max_tokens: usize,
        max_pairs: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let capacity = validate_device_expert_csr_capacity(n_expert, max_tokens, max_pairs)?;
        Ok(Self {
            ex_ids: engine.htod_i32(&vec![0; capacity.max_active_experts])?,
            ex_off: engine.htod_i32(&vec![0; capacity.max_active_experts + 1])?,
            ex_pairs: engine.htod_i32(&vec![0; capacity.max_pairs])?,
            pair_tok: engine.htod_i32(&vec![0; capacity.max_pairs])?,
            n_expert,
            active_experts: 0,
            n_tokens: 0,
            n_pairs: 0,
            max_tokens,
            max_pairs,
        })
    }

    pub fn refresh(
        &mut self,
        engine: &Engine,
        csr: &ExpertCsr,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let capacity =
            validate_device_expert_csr_capacity(self.n_expert, self.max_tokens, self.max_pairs)?;
        validate_device_expert_csr_refresh(
            capacity,
            csr.n_expert,
            csr.ex_ids.len(),
            csr.n_tokens,
            csr.ex_pairs.len(),
        )?;
        let device = engine.ctx().ordinal();
        if self.ex_ids.ordinal() != device
            || self.ex_off.ordinal() != device
            || self.ex_pairs.ordinal() != device
            || self.pair_tok.ordinal() != device
        {
            return Err(
                format!("device expert CSR capacity is not resident on device {device}").into(),
            );
        }
        engine.htod_i32_into(&mut self.ex_ids, &csr.ex_ids)?;
        engine.htod_i32_into(&mut self.ex_off, &csr.ex_off)?;
        engine.htod_i32_into(&mut self.ex_pairs, &csr.ex_pairs)?;
        engine.htod_i32_into(&mut self.pair_tok, &csr.pair_tok)?;
        self.active_experts = csr.ex_ids.len();
        self.n_tokens = csr.n_tokens;
        self.n_pairs = csr.ex_pairs.len();
        Ok(())
    }

    pub fn clear(&mut self) {
        self.active_experts = 0;
        self.n_tokens = 0;
        self.n_pairs = 0;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GroupedFp8WorkspaceShape {
    activation_len: usize,
    output_len: usize,
}

fn validate_grouped_fp8_workspace_shape(
    in_features: usize,
    out_features: usize,
    n_tokens: usize,
    n_pairs: usize,
) -> Result<GroupedFp8WorkspaceShape, String> {
    if in_features == 0
        || out_features == 0
        || n_tokens == 0
        || n_pairs == 0
        || !in_features.is_multiple_of(16)
        || in_features > i32::MAX as usize
        || out_features > i32::MAX as usize
        || n_tokens > i32::MAX as usize
        || n_pairs > i32::MAX as usize
    {
        return Err(format!(
            "invalid grouped FP8 workspace in={in_features} out={out_features} \
             tokens={n_tokens} pairs={n_pairs}"
        ));
    }
    let activation_len = n_tokens
        .checked_mul(in_features)
        .ok_or("grouped FP8 activation length overflow")?;
    let output_len = n_pairs
        .checked_mul(out_features)
        .ok_or("grouped FP8 output length overflow")?;
    Ok(GroupedFp8WorkspaceShape {
        activation_len,
        output_len,
    })
}

fn validate_grouped_fp8_workspace_active_shape(
    in_features: usize,
    out_features: usize,
    max_tokens: usize,
    max_pairs: usize,
    n_tokens: usize,
    n_pairs: usize,
) -> Result<GroupedFp8WorkspaceShape, String> {
    validate_grouped_fp8_workspace_shape(in_features, out_features, max_tokens, max_pairs)?;
    let active =
        validate_grouped_fp8_workspace_shape(in_features, out_features, n_tokens, n_pairs)?;
    if n_tokens > max_tokens || n_pairs > max_pairs {
        return Err(format!(
            "grouped FP8 active shape tokens={n_tokens} pairs={n_pairs} exceeds capacity \
             tokens={max_tokens} pairs={max_pairs}"
        ));
    }
    Ok(active)
}

/// Caller-owned persistent buffers for grouped block-E4M3 projections.
///
/// Allocation and routing-plan upload happen outside the hot projection path. `quantize` and
/// `project` overwrite their complete buffers and therefore introduce no per-call allocations.
pub struct Fp8GroupedWorkspace {
    act_scratch: CudaSlice<u8>,
    output: CudaSlice<f32>,
    in_features: usize,
    out_features: usize,
    n_tokens: usize,
    n_pairs: usize,
    max_tokens: usize,
    max_pairs: usize,
}

impl Fp8GroupedWorkspace {
    pub fn new(
        engine: &Engine,
        in_features: usize,
        out_features: usize,
        n_tokens: usize,
        n_pairs: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let shape =
            validate_grouped_fp8_workspace_shape(in_features, out_features, n_tokens, n_pairs)?;
        let act_bytes = unsafe { memra_mmq_fp8_blk_act_bytes(in_features as i32, n_tokens as i32) };
        if act_bytes == 0 {
            return Err("grouped FP8 activation scratch size is zero".into());
        }
        Ok(Self {
            act_scratch: engine.alloc_u8_uninit(act_bytes)?,
            output: engine.uninit(shape.output_len)?,
            in_features,
            out_features,
            n_tokens,
            n_pairs,
            max_tokens: n_tokens,
            max_pairs: n_pairs,
        })
    }

    pub fn quantize(
        &mut self,
        engine: &Engine,
        activations: &CudaSlice<f32>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.quantize_for_shape(engine, activations, self.n_tokens, self.n_pairs)
    }

    /// Quantize an active prefix while retaining the workspace's stable capacity pointers.
    pub fn quantize_for_shape(
        &mut self,
        engine: &Engine,
        activations: &CudaSlice<f32>,
        n_tokens: usize,
        n_pairs: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let shape = validate_grouped_fp8_workspace_active_shape(
            self.in_features,
            self.out_features,
            self.max_tokens,
            self.max_pairs,
            n_tokens,
            n_pairs,
        )?;
        let device = engine.ctx().ordinal();
        if activations.len() < shape.activation_len
            || activations.ordinal() != device
            || self.act_scratch.ordinal() != device
        {
            return Err(format!(
                "grouped FP8 activation len/device {}/{} does not cover {}x{} on device {}",
                activations.len(),
                activations.ordinal(),
                n_tokens,
                self.in_features,
                device,
            )
            .into());
        }
        let stream = engine.gpu.stream();
        let (x_p, _gx) = activations.device_ptr(&stream);
        let (scratch_p, _gs) = self.act_scratch.device_ptr_mut(&stream);
        let rc = unsafe {
            memra_mmq_fp8_blk_quantize_act(
                x_p as *const f32,
                scratch_p as *mut core::ffi::c_void,
                self.in_features as i32,
                n_tokens as i32,
                stream.cu_stream() as *mut core::ffi::c_void,
            )
        };
        if rc != 0 {
            return Err(format!("memra_mmq_fp8_blk_quantize_act rc={rc}").into());
        }
        self.n_tokens = n_tokens;
        self.n_pairs = n_pairs;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &mut self,
        engine: &Engine,
        bank_codes: &CudaSlice<u8>,
        bank_scales: &CudaSlice<f32>,
        csr: &DeviceExpertCsr,
        code_stride: usize,
        scale_stride: usize,
        out_scale: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if csr.n_tokens != self.n_tokens || csr.n_pairs != self.n_pairs {
            return Err(format!(
                "grouped FP8 CSR/workspace mismatch tokens {} != {}, pairs {} != {}",
                csr.n_tokens, self.n_tokens, csr.n_pairs, self.n_pairs
            )
            .into());
        }
        let want_code_stride = self
            .in_features
            .checked_mul(self.out_features)
            .ok_or("grouped FP8 code stride overflow")?;
        let want_scale_stride = self.in_features.div_ceil(128) * self.out_features.div_ceil(128);
        if code_stride < want_code_stride || scale_stride < want_scale_stride {
            return Err(format!(
                "grouped FP8 expert strides codes {code_stride} < {want_code_stride}, \
                 scales {scale_stride} < {want_scale_stride}"
            )
            .into());
        }
        let code_count = csr
            .n_expert
            .checked_mul(code_stride)
            .ok_or("grouped FP8 expert code count overflow")?;
        let scale_count = csr
            .n_expert
            .checked_mul(scale_stride)
            .ok_or("grouped FP8 expert scale count overflow")?;
        if bank_codes.len() < code_count || bank_scales.len() < scale_count {
            return Err(format!(
                "grouped FP8 expert bank too small codes {} < {}, scales {} < {}",
                bank_codes.len(),
                code_count,
                bank_scales.len(),
                scale_count,
            )
            .into());
        }
        if !out_scale.is_finite() {
            return Err(format!("grouped FP8 output scale is not finite: {out_scale}").into());
        }
        let device = engine.ctx().ordinal();
        if bank_codes.ordinal() != device
            || bank_scales.ordinal() != device
            || csr.ex_ids.ordinal() != device
            || csr.ex_off.ordinal() != device
            || csr.ex_pairs.ordinal() != device
            || csr.pair_tok.ordinal() != device
            || self.act_scratch.ordinal() != device
            || self.output.ordinal() != device
        {
            return Err(format!(
                "grouped FP8 bank, CSR, and workspace must all reside on device {device}"
            )
            .into());
        }
        let stream = engine.gpu.stream();
        let (codes_p, _gc) = bank_codes.device_ptr(&stream);
        let (scales_p, _gs) = bank_scales.device_ptr(&stream);
        let (ids_p, _gi) = csr.ex_ids.device_ptr(&stream);
        let (off_p, _go) = csr.ex_off.device_ptr(&stream);
        let (pairs_p, _gp) = csr.ex_pairs.device_ptr(&stream);
        let (tok_p, _gt) = csr.pair_tok.device_ptr(&stream);
        let (act_p, _ga) = self.act_scratch.device_ptr(&stream);
        let (output_p, _gy) = self.output.device_ptr_mut(&stream);
        let rc = unsafe {
            memra_mmq_fp8_blk_grouped(
                codes_p as *const core::ffi::c_void,
                scales_p as *const f32,
                ids_p as *const i32,
                off_p as *const i32,
                pairs_p as *const i32,
                tok_p as *const i32,
                act_p as *const core::ffi::c_void,
                output_p as *mut f32,
                self.in_features as i32,
                self.out_features as i32,
                csr.n_expert as i32,
                csr.active_experts as i32,
                csr.n_pairs as i32,
                csr.n_tokens as i32,
                code_stride,
                scale_stride,
                stream.cu_stream() as *mut core::ffi::c_void,
                out_scale,
            )
        };
        if rc != 0 {
            return Err(format!("memra_mmq_fp8_blk_grouped rc={rc}").into());
        }
        Ok(())
    }

    pub fn output(&self) -> &CudaSlice<f32> {
        &self.output
    }

    pub fn output_len(&self) -> usize {
        self.n_pairs * self.out_features
    }
}

#[cfg(test)]
mod grouped_fp8_tests {
    use super::{
        DeviceExpertCsrCapacity, ExpertCsr, GroupedFp8WorkspaceShape,
        validate_device_expert_csr_capacity, validate_device_expert_csr_refresh,
        validate_grouped_fp8_workspace_active_shape, validate_grouped_fp8_workspace_shape,
    };

    #[test]
    fn token_routes_build_stable_expert_major_csr() {
        let csr = ExpertCsr::from_token_routes(4, 2, 3, &[2, 0, 2, 1, 0, 3]).unwrap();
        assert_eq!(csr.ex_ids, vec![0, 1, 2, 3]);
        assert_eq!(csr.ex_off, vec![0, 2, 3, 5, 6]);
        assert_eq!(csr.ex_pairs, vec![1, 4, 3, 0, 2, 5]);
        assert_eq!(csr.pair_tok, vec![0, 0, 0, 1, 1, 1]);
    }

    #[test]
    fn explicit_pair_rows_remain_indexed_by_pair_id() {
        let csr = ExpertCsr::from_pair_rows(2, 3, &[1, 0, 1], &[2, 0, 1]).unwrap();
        assert_eq!(csr.ex_ids, vec![0, 1]);
        assert_eq!(csr.ex_off, vec![0, 1, 3]);
        assert_eq!(csr.ex_pairs, vec![1, 0, 2]);
        assert_eq!(csr.pair_tok, vec![2, 0, 1]);
    }

    #[test]
    fn csr_validation_rejects_bad_routes_and_parts() {
        assert!(ExpertCsr::from_token_routes(4, 2, 3, &[0, 1]).is_err());
        assert!(ExpertCsr::from_pair_rows(2, 1, &[2], &[0]).is_err());
        assert!(ExpertCsr::from_pair_rows(2, 1, &[0], &[1]).is_err());
        assert!(
            ExpertCsr::from_parts(2, 2, vec![0, 1], vec![0, 1, 2], vec![0, 0], vec![0, 1]).is_err()
        );
        assert!(
            ExpertCsr::from_parts(2, 2, vec![1, 0], vec![0, 1, 2], vec![0, 1], vec![0, 1]).is_err()
        );
    }

    #[test]
    fn csr_segments_are_not_limited_to_one_kernel_tile() {
        let selected = vec![0usize; 17];
        let rows = (0..17).collect::<Vec<_>>();
        let csr = ExpertCsr::from_pair_rows(1, 17, &selected, &rows).unwrap();
        assert_eq!(csr.ex_off, vec![0, 17]);
        assert_eq!(csr.ex_pairs, (0..17).collect::<Vec<i32>>());
    }

    #[test]
    fn workspace_shape_validation_is_pure_and_checked() {
        assert_eq!(
            validate_grouped_fp8_workspace_shape(4096, 1280, 2, 16).unwrap(),
            GroupedFp8WorkspaceShape {
                activation_len: 8192,
                output_len: 20480,
            }
        );
        assert!(validate_grouped_fp8_workspace_shape(15, 128, 1, 1).is_err());
        assert!(validate_grouped_fp8_workspace_shape(i32::MAX as usize + 1, 128, 1, 1,).is_err());
    }

    #[test]
    fn device_csr_capacity_admits_smaller_dynamic_schedules() {
        let capacity = validate_device_expert_csr_capacity(72, 8, 64).unwrap();
        assert_eq!(
            capacity,
            DeviceExpertCsrCapacity {
                n_expert: 72,
                max_active_experts: 64,
                max_tokens: 8,
                max_pairs: 64,
            }
        );
        validate_device_expert_csr_refresh(capacity, 72, 5, 3, 17).unwrap();
        assert!(validate_device_expert_csr_refresh(capacity, 72, 5, 9, 17).is_err());
        assert!(validate_device_expert_csr_refresh(capacity, 72, 5, 3, 65).is_err());
        assert!(validate_device_expert_csr_refresh(capacity, 71, 5, 3, 17).is_err());
        assert!(validate_device_expert_csr_refresh(capacity, 72, 0, 3, 17).is_err());
    }

    #[test]
    fn grouped_workspace_capacity_accepts_only_bounded_active_shapes() {
        assert_eq!(
            validate_grouped_fp8_workspace_active_shape(4096, 1280, 8, 64, 3, 17).unwrap(),
            GroupedFp8WorkspaceShape {
                activation_len: 3 * 4096,
                output_len: 17 * 1280,
            }
        );
        assert!(validate_grouped_fp8_workspace_active_shape(4096, 1280, 8, 64, 9, 17).is_err());
        assert!(validate_grouped_fp8_workspace_active_shape(4096, 1280, 8, 64, 3, 65).is_err());
    }
}

unsafe extern "C" {
    pub fn memra_bind_device(dev: i32) -> i32;
    /// Bytes needed for the block_fp4_mmq activation scratch for (in_f, n_tokens).
    pub fn memra_mmq_nvfp4_act_bytes(in_f: i32, n_tokens: i32) -> usize;
    /// Run the NVFP4 W4A4 MMQ prefill GEMM. y[n_tokens, out_f] = act[n_tokens, in_f] @ W[out_f, in_f]^T.
    ///   W_nvfp4_blocks : raw memra NVFP4 weight rows (block_nvfp4 36B blocks, in_f/64 per row).
    ///   act_f32        : f32 activation [n_tokens, in_f] (contiguous).
    ///   y              : f32 output [n_tokens, out_f].
    ///   act_scratch    : pre-alloc'd quant buffer >= memra_mmq_nvfp4_act_bytes(in_f, n_tokens).
    ///   per_token_scale = 1: two-level scaling (per-token row amax folded into the GEMM epilogue
    ///     + per-sub-block UE4M3).
    ///   per_token_scale = 0: the v1 sub-block-only quantizer, retained as the numeric oracle so
    ///     kernel-check can measure what the row scale bought, and as the rollback seam.
    ///   residual_k = 0: off.
    ///   residual_k > 0: the k largest-magnitude activation channels (ranked across the batch) are
    ///     zeroed before quantization and their exact f32 contribution is added back as a rank-k
    ///     correction. Requires per_token_scale = 1. Clamped to MMQ_MAX_RESIDUAL_K (64).
    /// Returns 0 on success, else (1000 + cudaError).
    pub fn memra_mmq_nvfp4_ex2(
        w_nvfp4_blocks: *const core::ffi::c_void,
        act_f32: *const f32,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        act_scratch: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
        out_scale: f32,
        per_token_scale: i32,
        residual_k: i32,
    ) -> i32;
    /// Bytes needed for the block_q8_1_mmq activation scratch for the NVFP4 W4A8 path.
    pub fn memra_mmq_nvfp4_w4a8_act_bytes(in_f: i32, n_tokens: i32) -> usize;
    /// Run the NVFP4 W4A8 MMQ prefill GEMM (STAGE 2 accuracy-safe rung). Same fast MMQ tile as
    /// memra_mmq_nvfp4_ex2 (W4A4) but the non-Blackwell int8 pair: weight FP4 LUT-dequantized to int8 at
    /// tile-load, activation stays q8_1 int8 (D4, the same quant class as the default int8 GEMM).
    /// `rp`: 0 = GGUF 36B-block weight layout, 1 = A6 split-plane repack (the resident decode
    /// layout). The rp tile loader is a pure address remap of the GGUF loader (same dequant math,
    /// same FP op order) — output is bit-identical either way.
    /// Same contract as memra_mmq_nvfp4_ex2 otherwise. Returns 0 or (1000 + cudaError).
    pub fn memra_mmq_nvfp4_w4a8(
        w_nvfp4_blocks: *const core::ffi::c_void,
        act_f32: *const f32,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        act_scratch: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
        out_scale: f32,
        rp: i32,
    ) -> i32;
    /// Run the CALIBRATED NVFP4 prefill GEMM (qwen35-prefill-nvfp4-a4-v1): FP4 activations with
    /// dynamic per-16 UE4M3 block scales around a per-linear CALIBRATED global multiplier
    /// (`input_scale` = amax/(6*448) fitted offline), against the same untouched NVFP4 weight
    /// bytes. This is the W4A4 tile the uncalibrated arm was refused on (relative L2 ~0.086,
    /// research/qwen-prefill-fp4-gemm-20260909); the global scale is what makes the activation
    /// range representable. Reserved for PREFILL: decode and speculative verify never call it.
    /// `rp` selects the weight layout exactly as in memra_mmq_nvfp4_w4a8.
    /// Returns 0, 2902 (bad shape/scale), 2901 (unbuilt) or (1000 + cudaError).
    pub fn memra_mmq_nvfp4_calibrated_prefill(
        w_nvfp4_blocks: *const core::ffi::c_void,
        act_f32: *const f32,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        act_scratch: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
        weight_scale: f32,
        input_scale: f32,
        rp: i32,
        clip_stats: *mut core::ffi::c_void,
    ) -> i32;
    /// Accumulate |x| statistics into one program slot's counter block. Gate-harness only.
    pub fn memra_a4_stats_accumulate(
        x: *const f32,
        n: i64,
        slot: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// Bytes the calibrated prefill quantizer writes for (in_f, rows). NOT interchangeable with
    /// `memra_mmq_nvfp4_w4a8_act_bytes`: a different block layout over a row count padded to 128.
    pub fn memra_mmq_nvfp4_calibrated_prefill_act_bytes(in_f: i32, rows: i32) -> usize;
    /// Bytes for the block_e4m3_mmq activation scratch (footprint-identical to block_q8_1_mmq).
    pub fn memra_mmq_nvfp4_f8f4_act_bytes(in_f: i32, n_tokens: i32) -> usize;
    /// R-B W4A8-FP8 MMQ prefill GEMM (research/prefill-mxf8f6f4-design.md): NVFP4 per-16 scales
    /// fold into e4m3 weight VALUES at tile load; e4m3 activations; ONE kind::f8f6f4 m16n8k32
    /// MMA (381-TF class) where the int8 path issues two imma k16. NEW NUMERIC CONFIG — own
    /// battery. Same contract/rp semantics as memra_mmq_nvfp4_w4a8. Returns 0 / 1000+cudaError /
    /// 2000+cudaError.
    pub fn memra_mmq_nvfp4_f8f4(
        w_nvfp4_blocks: *const core::ffi::c_void,
        act_f32: *const f32,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        act_scratch: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
        out_scale: f32,
        rp: i32,
    ) -> i32;
    /// GEMM-only F8F4 entry: `act_scratch` already holds the block_e4m3_mmq activation (written
    /// by the F8F4 quantizer or its fused silu twin). `memra_mmq_nvfp4_f8f4` is exactly the
    /// quantizer followed by this call. Returns 0 / 2000+cudaError (2904 on the stub build).
    pub fn memra_mmq_nvfp4_f8f4_preq(
        w_nvfp4_blocks: *const core::ffi::c_void,
        act_scratch: *const core::ffi::c_void,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        stream: *mut core::ffi::c_void,
        out_scale: f32,
        rp: i32,
    ) -> i32;
    /// The F8F4 activation quantizer with silu(gate) * up formed in-register exactly as
    /// `silu_mul_f32` forms it; gate/up are [n_tokens, s01] f32. Returns 0 / 1000+cudaError,
    /// the code `memra_mmq_nvfp4_f8f4` reports for its own quantizer launch.
    pub fn memra_mmq_nvfp4_f8f4_quantize_act_silu(
        gate: *const f32,
        up: *const f32,
        vy: *mut core::ffi::c_void,
        in_f: i32,
        n_tokens: i32,
        s01: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// The F8F4 e4m3 activation quantizer (block_e4m3_mmq layout); x is [n_tokens, s01] f32.
    pub fn memra_mmq_nvfp4_f8f4_quantize_act(
        x: *const f32,
        vy: *mut core::ffi::c_void,
        in_f: i32,
        n_tokens: i32,
        s01: i64,
        stream: *mut core::ffi::c_void,
    );
    /// F8F4 v2 (GB10 prefill lane): bytes of the v2-layout activation scratch for (in_f, rows).
    pub fn memra_mmq_nvfp4_f8f4_v2_act_bytes(in_f: i32, n_tokens: i32) -> usize;
    /// The F8F4 activation quantizer with the v2 store: the bytes and scales the block_e4m3_mmq
    /// quantizer writes, placed row-major plus a k-major scale plane for the v2 GEMM.
    pub fn memra_mmq_nvfp4_f8f4_v2_quantize_act(
        x: *const f32,
        vy: *mut core::ffi::c_void,
        in_f: i32,
        n_tokens: i32,
        s01: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// The fused silu(gate) * up twin of `memra_mmq_nvfp4_f8f4_v2_quantize_act`.
    pub fn memra_mmq_nvfp4_f8f4_v2_quantize_act_silu(
        gate: *const f32,
        up: *const f32,
        vy: *mut core::ffi::c_void,
        in_f: i32,
        n_tokens: i32,
        s01: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// Bytes of the per-call weight image the v2 GEMM folds an out_f x in_f NVFP4 weight into.
    pub fn memra_mmq_nvfp4_f8f4_v2_img_bytes(in_f: i32, out_f: i32) -> usize;
    /// v2 F8F4 GEMM: image pre-pass into `img`, then the pipelined tile over a v2-layout
    /// activation. Bit-identical to `memra_mmq_nvfp4_f8f4_preq` on the same activation values.
    /// Requires in_f % 256 == 0. `v3`: 0 the v2 mainloop, 1 the TMA-fed v3 mainloop (v2 when a
    /// tensor map cannot be encoded), 2 v3 or 3000+cudaErrorInvalidValue; every arm gives the same
    /// bits. Returns 0 / 3000+cudaError / 3998 (shape) / 2905 (stub build).
    pub fn memra_mmq_nvfp4_f8f4_v2_preq(
        w_nvfp4_blocks: *const core::ffi::c_void,
        act_scratch: *const core::ffi::c_void,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        img: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
        out_scale: f32,
        rp: i32,
        v3: i32,
    ) -> i32;
    /// `memra_mmq_nvfp4_f8f4_v2_preq` with the residual add in the epilogue: `y = res + W x`, the
    /// bytes the plain GEMM then `add_f32(res, y)` write. `res` and `y` are distinct [n_tokens,
    /// out_f] f32 buffers. `v3` and the returns as for the plain entry (3998 also for a null or
    /// aliased `res`).
    pub fn memra_mmq_nvfp4_f8f4_v2_preq_resid(
        w_nvfp4_blocks: *const core::ffi::c_void,
        act_scratch: *const core::ffi::c_void,
        res: *const f32,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        img: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
        out_scale: f32,
        rp: i32,
        v3: i32,
    ) -> i32;
    /// The dense FFN's gate and up v2 GEMMs and the down GEMM's activation quantize in one launch:
    /// writes silu(gate) * up as the v2 activation of an nf-wide input at `act_out`. Bit-identical
    /// to the two plain v2 GEMMs then `memra_mmq_nvfp4_f8f4_v2_quantize_act_silu`. `img` holds
    /// `memra_mmq_nvfp4_f8f4_v2_img_bytes(in_f, 2 * nf)` bytes. `v3` as for
    /// `memra_mmq_nvfp4_f8f4_v2_preq`. Returns 0 / 3000+cudaError / 3998 (shape) / 2905 (stub build).
    pub fn memra_mmq_nvfp4_f8f4_v2_gateup_silu(
        w_gate: *const core::ffi::c_void,
        w_up: *const core::ffi::c_void,
        act_scratch: *const core::ffi::c_void,
        act_out: *mut core::ffi::c_void,
        in_f: i32,
        nf: i32,
        n_tokens: i32,
        img: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
        scale_gate: f32,
        scale_up: f32,
        rp: i32,
        v3: i32,
    ) -> i32;
    /// Bytes for the per-block FP8 MMQ activation scratch (delegates to the F8F4 sizing — the
    /// two arms deliberately share ONE activation format, `block_e4m3_mmq`).
    pub fn memra_mmq_fp8_blk_act_bytes(in_f: i32, n_tokens: i32) -> usize;
    pub fn memra_mmq_fp8_blk_quantize_act(
        act_f32: *const f32,
        act_scratch: *mut core::ffi::c_void,
        in_f: i32,
        n_tokens: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    pub fn memra_mmq_fp8_blk_grouped(
        bank_codes: *const core::ffi::c_void,
        bank_scales: *const f32,
        ex_ids: *const i32,
        ex_off: *const i32,
        ex_pairs: *const i32,
        pair_tok: *const i32,
        act_scratch: *const core::ffi::c_void,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_expert: i32,
        n_active: i32,
        n_pairs: i32,
        n_tokens: i32,
        code_stride: usize,
        scale_stride: usize,
        stream: *mut core::ffi::c_void,
        out_scale: f32,
    ) -> i32;
    /// Scale-grid dims for an [out_f x in_f] block-128 FP8 tensor (ceil-div by 128).
    pub fn memra_mmq_fp8_blk_scale_rows(out_f: i32) -> i32;
    pub fn memra_mmq_fp8_blk_scale_cols(in_f: i32) -> i32;
    /// PER-BLOCK FP8 MMQ prefill GEMM (cu/mmq_fp8_blk.cu, P1 option (b)): consumes the
    /// Qwen-official e4m3 weight bytes + the per-[128x128] f32 scale grid DIRECTLY. The weight
    /// side is never re-quantized (the checkpoint bytes are the MMA A operand), so unlike ARM A's
    /// per-tensor fold there is no precision loss; unlike ARM B' it does not land on the Q8_0
    /// floor. `blk_scales` is device f32 [ceil(out_f/128) x ceil(in_f/128)], row-major.
    /// Requires in_f % 16 == 0. Returns 0 / 1 (bad dims) / 1000+cudaError / 2000+cudaError.
    pub fn memra_mmq_fp8_blk(
        w_e4m3: *const core::ffi::c_void,
        blk_scales: *const f32,
        act_f32: *const f32,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        act_scratch: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
        out_scale: f32,
    ) -> i32;
    /// Count e4m3 NaN codes (magnitude 0x7F) in a device weight buffer. Those decode to NaN in
    /// hardware but to 0.0 in the host/ARM B' convention, so a tensor containing any must NOT
    /// ride `memra_mmq_fp8_blk`. `out_count` is a device u32 (zeroed by the call).
    pub fn memra_fp8_blk_count_nan(
        w_e4m3: *const core::ffi::c_void,
        nbytes: usize,
        out_count: *mut u32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// Bytes needed for the block_q8_1_mmq activation scratch (shared by Q4_K and Q5_K).
    pub fn memra_mmq_q45k_act_bytes(in_f: i32, n_tokens: i32) -> usize;
    /// Run the Q4_K W4A8 MMQ prefill GEMM. y[n_tokens, out_f] = act[n_tokens, in_f] @ W[out_f, in_f]^T
    /// over raw ggml block_q4_K weight rows (in_f/256 144B superblocks per row); act_scratch
    /// >= memra_mmq_q45k_act_bytes(in_f, n_tokens). Returns 0 or (1000 + cudaError).
    pub fn memra_mmq_q4_K(
        w_q4k_blocks: *const core::ffi::c_void,
        act_f32: *const f32,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        act_scratch: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// Run the Q5_K W4A8 MMQ prefill GEMM (176B superblocks). Same contract as memra_mmq_q4_K.
    pub fn memra_mmq_q5_K(
        w_q5k_blocks: *const core::ffi::c_void,
        act_f32: *const f32,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        act_scratch: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
    ) -> i32;

    /// Bytes needed for the block_q8_1_mmq (D4) activation scratch for the Q8_0 MMQ path.
    pub fn memra_mmq_q8_0_act_bytes(in_f: i32, n_tokens: i32) -> usize;
    /// Run the Q8_0 int8-MMA MMQ prefill GEMM (MEMRA_PP_Q8MMQ). Conventional xy-tiling only (no fixup
    /// scratch). Weight = raw ggml block_q8_0 rows (34B blocks, in_f/32 per row); activation is
    /// quantized internally to q8_1 D4. Requires in_f % 32 == 0. Returns 0 or (1000 + cudaError).
    pub fn memra_mmq_q8_0(
        w_q8_0_blocks: *const core::ffi::c_void,
        act_f32: *const f32,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        act_scratch: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
    ) -> i32;

    // ---- Q1 accumulator instrument (cu/mmq_q8_0_f32acc.cu, lane/fp8-v3-gate) ----
    // The Q8_0 MMQ floor's GEMM with the accumulator as its ONE free variable: arm S32 is the
    // floor's `mma...s32.s8.s8.s32`, arm F32 is the same m16n8k32 shape and the same A/B/D fragment
    // ABI with `mma...kind::f8f6f4...f32.e4m3.e4m3.f32` — the op cu/mmq_fp8_blk.cu accumulates in.
    // Both take a PRE-QUANTIZED block_q8_1_mmq activation buffer, so the measurement is GEMM-only
    // and cannot differ by a quantizer. Research instrument only: no dispatch seam, and neither arm's
    // output is a numeric claim (see the TU header).
    /// Activation-scratch bytes for the accumulator instrument (same padding rule as the floor).
    pub fn memra_accprobe_act_bytes(in_f: i32, n_tokens: i32) -> usize;
    /// ARM S32 — the floor's GEMM verbatim, s32 accumulate. Returns 0, 1, or 1000+cudaError.
    pub fn memra_accprobe_gemm_s32(
        w_q8_0_blocks: *const core::ffi::c_void,
        act_q: *const core::ffi::c_void,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// ARM F32 — byte-identical kernel, f32 accumulate over the e4m3 reading of the same bytes.
    pub fn memra_accprobe_gemm_f32(
        w_q8_0_blocks: *const core::ffi::c_void,
        act_q: *const core::ffi::c_void,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;

    /// Bytes needed for the block_q8_1_mmq (D4) activation scratch for the Q4_0 MMQ path.
    pub fn memra_mmq_q4_0_act_bytes(in_f: i32, n_tokens: i32) -> usize;
    /// Quantize-only entry (quantize-once seam): f32 activation -> block_q8_1_mmq scratch.
    pub fn memra_mmq_q4_0_quant_act(
        act_f32: *const f32,
        act_scratch: *mut core::ffi::c_void,
        in_f: i32,
        n_tokens: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// Run the Q4_0 int8-MMA MMQ prefill GEMM (MEMRA_PP_Q4MMQ) on a pre-quantized scratch (from
    /// memra_mmq_q4_0_quant_act). Nibbles dequant to int8 at tile-load (the -8 zero-point folds
    /// into the quants, D4 epilogue — same accuracy class as the Q8_0 MMQ). `rp`: 0 = raw ggml
    /// 18B blocks, 1 = MEMRA_Q4RP split-plane repack (qs plane + fp16 d plane) — pure address
    /// remap, bit-identical output either way. Requires in_f % 32 == 0.
    pub fn memra_mmq_q4_0_gemm(
        w_q4_0: *const core::ffi::c_void,
        act_scratch: *const core::ffi::c_void,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        stream: *mut core::ffi::c_void,
        rp: i32,
    ) -> i32;
    /// Stream-k fixup scratch bytes (one [MMQ_X x MMQ_Y] f32 slot per SM).
    pub fn memra_mmq_q4_0_fixup_bytes() -> usize;
    /// Stream-k GEMM entry: deterministic form selection, with the SK form itself
    /// falling back to tiling when wave efficiency is at least 90%.
    pub fn memra_mmq_q4_0_gemm_sk(
        w_q4_0: *const core::ffi::c_void,
        act_scratch: *const core::ffi::c_void,
        y: *mut f32,
        fixup_scratch: *mut core::ffi::c_void,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        stream: *mut core::ffi::c_void,
        rp: i32,
    ) -> i32;

    // ---- IQ3_S / IQ4_XS expert-segmented int8-MMA MMQ (cu/mmq_iq_experts.cu, MEMRA_MOE_MMA) ----
    /// Bytes for the token-major block_q8_1_mmq activation scratch (in_f, n_tokens).
    pub fn memra_mmq_iq_experts_act_bytes(in_f: i32, n_tokens: i32) -> usize;
    /// Quantize token-major f32 activation [n_tokens, in_f] -> block_q8_1_mmq (D4). Returns 0 or 1000+err.
    pub fn memra_mmq_iq_quantize_act(
        act_f32: *const f32,
        act_scratch: *mut core::ffi::c_void,
        in_f: i32,
        n_tokens: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// Fused act-epilogue: silu/gelu(gate)*up + q8_1_mmq (D4) quantize in ONE launch — no f32 act
    /// buffer. gate/up pair-major [n_tokens, in_f]; scratch identical to memra_mmq_iq_quantize_act.
    /// act_kind: 0=silu*mul, 1=gelu_tanh*mul. Byte-identical to the two-pass path (kernel-check gated).
    pub fn memra_mmq_iq_fused_act_quant(
        gate: *const f32,
        up: *const f32,
        act_scratch: *mut core::ffi::c_void,
        in_f: i32,
        n_tokens: i32,
        act_kind: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    /// Expert-segmented IQ MMA MMQ. Same CSR shape as moe_pairs_matvec_q8_dec: `table` = [3,n_expert]
    /// device slab ptrs, CSR ex_ids/ex_off/ex_pairs group pairs by expert, pair_tok gathers the
    /// activation row. y = [n_pairs, out_f] pair-major. `act_scratch` pre-quantized over n_tokens.
    /// qtype: 5=IQ4_XS, 6=IQ3_S. Returns 0 or 1000+cudaError.
    /// Dense-trunk IQ4_XS MMQ (lane/kquant-tile-loaders): the dense analog of the expert
    /// kernel for non-expert IQ4_XS 2-D matmuls (the KAT-Coder trunk class). Quantizes the
    /// f32 activation to D4 q8_1_mmq internally; `act_scratch` sized by
    /// `memra_mmq_iq_experts_act_bytes`. Requires in_f % 256 == 0.
    pub fn memra_mmq_iq4xs_dense(
        w_blocks: *const core::ffi::c_void,
        act_f32: *const f32,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_tokens: i32,
        row_bytes: i64,
        act_scratch: *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    pub fn memra_mmq_iq_experts(
        table: *const u64,
        proj: i32,
        n_expert: i32,
        ex_ids: *const i32,
        ex_off: *const i32,
        ex_pairs: *const i32,
        pair_tok: *const i32,
        act_scratch: *const core::ffi::c_void,
        y: *mut f32,
        in_f: i32,
        out_f: i32,
        n_active: i32,
        n_tokens: i32,
        qtype: i32,
        row_bytes: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;

    // ---- MoE grouped f16 GEMM (cu/moe_f16_grouped.cu, round 46 arc 2) ----
    pub fn memra_moe_f16g_dequant(
        table: *const u64,
        proj: i32,
        n_expert: i32,
        ex_ids: *const i32,
        w_f16: *mut core::ffi::c_void,
        in_f: i32,
        out_f: i32,
        n_active: i32,
        qtype: i32,
        row_bytes: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    pub fn memra_moe_f16g_gather_act(
        x: *const f32,
        pair_tok_or_null: *const i32,
        act_f16: *mut core::ffi::c_void,
        row_scale: *mut f32,
        in_f: i32,
        n_pairs: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    pub fn memra_moe_f16g_h2f_scaled(
        src_f16: *const core::ffi::c_void,
        dst: *mut f32,
        row_scale: *const f32,
        ncols: i32,
        nrows: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    pub fn memra_moe_f16g_gemm(
        w_f16: *const core::ffi::c_void,
        act_f16: *const core::ffi::c_void,
        y_f16: *mut core::ffi::c_void,
        ex_off_host: *const i32,
        n_active: i32,
        in_f: i32,
        out_f: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    pub fn memra_moe_f16g_h2f(
        src_f16: *const core::ffi::c_void,
        dst: *mut f32,
        n: usize,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    // Single-kernel grouped GEMM (MEMRA_MOE_F16G=2, rounds 49+51): on OUR stream, f32 C with
    // the act row-scale folded in — no cublas internal-stream race, no sync. Round 51 runs it
    // as a persistent problem-visitor over the real tiles with two tile forms (32x64 tail
    // / 128x64x64 3-stage): shape_sel < 0 = the round-49 grid-scan kernel (rollback
    // arm); else groups with m_e >= cross ride the 128 form. ex_off_host sizes the visitor
    // grids host-side (the offsets are already there at the call site — no extra transfer).
    // tail != 0 (lane/sk-tail-form): sub-cross groups ride the DEEP tail (32x64x64 3-stage);
    // 0 = the round-51 2-stage 32x64x32 (MEMRA_F16G_TAIL=0 rollback). Byte-identical arms.
    pub fn memra_moe_f16g_gemm_sk(
        w_f16: *const core::ffi::c_void,
        act_f16: *const core::ffi::c_void,
        y_f32: *mut f32,
        row_scale: *const f32,
        ex_off_dev: *const i32,
        ex_off_host: *const i32,
        n_active: i32,
        max_m: i32,
        in_f: i32,
        out_f: i32,
        shape_sel: i32,
        cross: i32,
        tail: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    // DIRECT-FROM-QUANT sk visitor grouped GEMM (lane/kquant-tile-loaders + iq-direct-loaders):
    // the visitor forms with the B (weight) tiles dequanted in-register from the expert
    // superblocks — no f16 dequant workspace pass. Bit-identical to the workspace path by
    // construction (kernel-check "f16g-kq-direct"). qtype: QT_Q4_K | QT_Q6_K | QT_IQ4_XS |
    // QT_IQ3_S; rc=2 = not admitted here (caller keeps the dequant-workspace path).
    // tail: as memra_moe_f16g_gemm_sk.
    // ModelOpt-only device-metadata arm: null ex_off_host uses fixed persistent
    // grids and device-computed tile counts. Other quant types require host offsets.
    pub fn memra_moe_kq_gemm_sk(
        table: *const u64,
        proj: i32,
        n_expert: i32,
        ex_ids: *const i32,
        act_f16: *const core::ffi::c_void,
        y_f32: *mut f32,
        row_scale: *const f32,
        ex_off_dev: *const i32,
        ex_off_host: *const i32,
        n_active: i32,
        max_m: i32,
        in_f: i32,
        out_f: i32,
        qtype: i32,
        cross: i32,
        tail: i32,
        row_bytes: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    // Gate-only DSV4 m_e=1 tensor-core tail. The grouped caller selects it only
    // through the process-local m1 gate after the exactness/perf receipts; it
    // is not a serving default.
    pub fn memra_moe_kq_gemm_sk_m1(
        table: *const u64,
        n_expert: i32,
        ex_ids: *const i32,
        act_f16: *const core::ffi::c_void,
        y_f32: *mut f32,
        row_scale: *const f32,
        ex_off_dev: *const i32,
        n_active: i32,
        in_f: i32,
        out_f: i32,
        row_bytes: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    // DSV4 matrix plain-decode gate/up + weighted SwiGLU fusion.  Narrow
    // ModelOpt-only arm: one-row CSR groups, same f16-MMA numeric class as the
    // two projection visitors, with FP8 intermediate quantization/down/scatter
    // left to the common path. Default OFF in the DSV4 caller.
    pub fn memra_moe_kq_gemm_sk_gu(
        table: *const u64,
        n_expert: i32,
        ex_ids: *const i32,
        act_f16: *const core::ffi::c_void,
        h_f32: *mut f32,
        row_scale: *const f32,
        macro_g: *const f32,
        macro_u: *const f32,
        route_w: *const f32,
        ex_off_dev: *const i32,
        n_active: i32,
        in_f: i32,
        out_f: i32,
        limit: f32,
        row_bytes: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    // Gate-only GU m_e=1 tensor-core work-elision twin. It retains the valid-row
    // MMA chain and epilogue while skipping invalid-row A/MMA work; only the
    // explicit process-local gate selects it, never the serving default.
    pub fn memra_moe_kq_gemm_sk_gu_m1(
        table: *const u64,
        n_expert: i32,
        ex_ids: *const i32,
        act_f16: *const core::ffi::c_void,
        h_f32: *mut f32,
        row_scale: *const f32,
        macro_g: *const f32,
        macro_u: *const f32,
        route_w: *const f32,
        ex_off_dev: *const i32,
        n_active: i32,
        in_f: i32,
        out_f: i32,
        limit: f32,
        row_bytes: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    // ModelOpt packed-half2 kq_store twins. These are process-local gate seams:
    // ordinary launchers keep their original 16-entry f32 shared LUT and static
    // shared allocation. Packed launchers add only a 256-entry half2 LUT in
    // dynamic shared memory and report successful enqueues through counters;
    // the serving default remains on the ordinary launchers.
    pub fn memra_moe_kq_gemm_sk_gu_half2(
        table: *const u64,
        n_expert: i32,
        ex_ids: *const i32,
        act_f16: *const core::ffi::c_void,
        h_f32: *mut f32,
        row_scale: *const f32,
        macro_g: *const f32,
        macro_u: *const f32,
        route_w: *const f32,
        ex_off_dev: *const i32,
        n_active: i32,
        in_f: i32,
        out_f: i32,
        limit: f32,
        row_bytes: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    // Composition of the existing GU-M1 and packed-half2 gate doors. This is
    // one successful <108,true,true> CUDA enqueue; the caller intentionally
    // advances both feature receipts for that same enqueue.
    pub fn memra_moe_kq_gemm_sk_gu_m1_half2(
        table: *const u64,
        n_expert: i32,
        ex_ids: *const i32,
        act_f16: *const core::ffi::c_void,
        h_f32: *mut f32,
        row_scale: *const f32,
        macro_g: *const f32,
        macro_u: *const f32,
        route_w: *const f32,
        ex_off_dev: *const i32,
        n_active: i32,
        in_f: i32,
        out_f: i32,
        limit: f32,
        row_bytes: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    pub fn memra_moe_kq_gemm_sk_m1_half2(
        table: *const u64,
        n_expert: i32,
        ex_ids: *const i32,
        act_f16: *const core::ffi::c_void,
        y_f32: *mut f32,
        row_scale: *const f32,
        ex_off_dev: *const i32,
        n_active: i32,
        in_f: i32,
        out_f: i32,
        row_bytes: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    pub fn memra_moe_kq_gemm_sk_gu_half2_dispatches() -> u64;
    pub fn memra_moe_kq_gemm_sk_m1_half2_dispatches() -> u64;
    // DSV4 one-token streaming visitor (memra #664, the plain one-row default): one warp per
    // n8 column tile over the full K, the same m16n8k16 chain and epilogue as the sktail
    // visitor, bit for bit. `slots` bounds grid.y; rows past the CSR end exit on the device.
    pub fn memra_moe_kq_m1_stream(
        table: *const u64,
        proj: i32,
        n_expert: i32,
        ex_ids: *const i32,
        act_f16: *const core::ffi::c_void,
        y_f32: *mut f32,
        row_scale: *const f32,
        ex_off_dev: *const i32,
        n_active: i32,
        slots: i32,
        in_f: i32,
        out_f: i32,
        row_bytes: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    pub fn memra_moe_kq_m1_stream_dispatches() -> u64;
    // DSV4 multi-row streaming visitor (the verify-round companion): the CTA at each 16-row
    // chunk start of a CSR group puts the chunk's rows in the MMA m16 dimension; the same chain and
    // epilogue as sktail per row, bit for bit. `slots` bounds grid.y.
    pub fn memra_moe_kq_mrow_stream(
        table: *const u64,
        proj: i32,
        n_expert: i32,
        ex_ids: *const i32,
        act_f16: *const core::ffi::c_void,
        y_f32: *mut f32,
        row_scale: *const f32,
        ex_off_dev: *const i32,
        n_active: i32,
        slots: i32,
        in_f: i32,
        out_f: i32,
        row_bytes: i64,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    pub fn memra_moe_kq_mrow_stream_dispatches() -> u64;
    // Component-test probe: 16 codes x 256 scale bytes of the visitor's f16 B value (`out`)
    // and the sktail store's value (`ref`).
    pub fn memra_moe_kq_m1_stream_dequant_probe(
        out: *mut u16,
        reference: *mut u16,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

/// W4A8-MMQ DEFAULT-FLIP seam (2026-07-05): the vendored MMQ prefill suite is DEFAULT-ON — NVFP4
/// takes the W4A8 MMQ tile (same int8 accuracy class as the int8 GEMM it replaces, all exactness
/// gates hold, ~1.9x pp512; the rp tile-loader arm coexists with the A6 split-plane repack) and
/// Q4_K/Q5_K take the vendored k-quant int8-MMA MMQ (also int8-class; gated with W4A8 in the same
/// battery — the predecessor's `MEMRA_MMQ_W4A8=1` arm engaged BOTH, this flip preserves exactly
/// that measured config). `MEMRA_MMQ_W4A8=0` = escape hatch back to the int8 GEMM prefill
/// everywhere. `MEMRA_MMQ=1` additionally switches GGUF-layout NVFP4 to the W4A4 mxf4nvf4 tile
/// (speed/accuracy tradeoff opt-in, unchanged).
pub fn mmq_w4a8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MEMRA_MMQ_W4A8")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Residual high-precision activation channels for the W4A4 MMQ prefill path.
/// `MEMRA_MMQ_RESIDUAL_K=<k>` keeps the k largest-magnitude activation channels out of the e2m1
/// quantized path and adds their exact f32 contribution back as a rank-k correction. k=0 (default)
/// is off; the kernel clamps to MMQ_MAX_RESIDUAL_K (64).
///
/// Read LIVE per call, not OnceLock'd, for the same reason `MEMRA_MMQ` is: the W4A4 exactness gate
/// sweeps arms inside ONE process against ONE set of loaded weights, and a cached first read would
/// pin every later arm to whatever the first one saw.
pub fn mmq_residual_k() -> i32 {
    std::env::var("MEMRA_MMQ_RESIDUAL_K")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(0)
        .clamp(0, 64)
}

/// Q8_0 MMQ prefill seam (lane/ppmmq lever 2, DEFAULT ON since 2026-07-09 — `MEMRA_PP_Q8MMQ=0`
/// reverts): routes Q8_0 dense
/// projections (m>=16) through the vendored int8-MMA MMQ (cu/mmq_q8_0.cu) instead of the hand-rolled
/// `qmatvec_gemm_q8_0` tiling GEMM. Its own numeric config (MMA f32 reduction order != the tiling
/// GEMM's) — gated with the full exactness battery, which promoted it (see below).
pub fn mmq_q8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Promotion battery (2026-07-09): argmax MATCH on 35B p1/p2/p3 + 9B p2/p3 (p4-16k OOMs
    // identically with and without the flag — pre-existing gate capacity limit, not this seam);
    // kernel-check ALL GREEN; run-spec K=1..8 PASS on 9B+35B. 35B pp 2456->3069 free-clock.
    *ON.get_or_init(|| {
        std::env::var("MEMRA_PP_Q8MMQ")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// IQ4_XS dense-trunk MMQ prefill seam (lane/kquant-tile-loaders, 2026-08-02): routes
/// NON-expert IQ4_XS 2-D projections (m>=16) through the vendored-machinery int8-MMA dense
/// MMQ (cu/mmq_iq_experts.cu `mmq_iq4xs_dense_kernel`) instead of the per-column dp4a grid
/// — the KAT-Coder prefill wall (0.169x vs llama; zero weight reuse across tokens,
/// research/kat-anomaly-20260802 §6). Its own numeric config (MMA reduction order) — gated
/// with the full exactness battery. m=1..15 decode/verify keep dp4a (dispatch parity).
/// `MEMRA_PP_IQMMQ=0` reverts.
pub fn mmq_iq4xs_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MEMRA_PP_IQMMQ")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Q4_0 MMQ prefill seam (gemma-4-12B lane, 2026-07-22): routes Q4_0 dense projections (m>=16)
/// through the vendored int8-MMA MMQ (cu/mmq_q4_0.cu) instead of the hand-rolled
/// `qmatvec_gemm_q4_0[_rp]` tiling GEMM (measured 77% of the 12B prime pass). Its own numeric
/// config (MMA f32 reduction order != the tiling GEMM's) — gated with the full exactness battery
/// before default-flip; `MEMRA_PP_Q4MMQ=0` reverts.
pub fn mmq_q4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MEMRA_PP_Q4MMQ")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

fn nvfp4_use_w4a8(rp: bool, w4a8_explicit: bool, w4a8_default: bool, mmq_explicit: bool) -> bool {
    // Split-plane weights have no W4A4 loader. Otherwise an explicit W4A8 request wins, then the
    // default applies only while MEMRA_MMQ is absent (MEMRA_MMQ=1 selects W4A4).
    rp || w4a8_explicit || (w4a8_default && !mmq_explicit)
}

#[cfg(test)]
mod b200_dry_policy_tests {
    use super::nvfp4_use_w4a8;

    #[test]
    fn nvfp4_default_and_explicit_routes_do_not_reach_sm100_stubs() {
        assert!(nvfp4_use_w4a8(false, false, true, false));
        assert!(!nvfp4_use_w4a8(false, false, true, true));
        assert!(nvfp4_use_w4a8(false, true, true, true));
        assert!(nvfp4_use_w4a8(true, false, false, true));
        assert!(!nvfp4_use_w4a8(false, false, false, false));
    }
}

impl Engine {
    /// True if `w` should take a vendored MMQ GEMM under the current env policy (see
    /// `mmq_w4a8_enabled`): NVFP4 needs in_f % 64 == 0, Q4_K/Q5_K need in_f % 256 == 0.
    pub fn mmq_supports(&self, w: &crate::model::GpuTensor) -> bool {
        use crate::model::GpuTensor;
        if crate::portable_mma_gated() {
            return false;
        }
        let mmq_opt_in = std::env::var("MEMRA_MMQ").is_ok();
        match w {
            // A6 split-plane repacked NVFP4: ONLY the W4A8 loader has an rp arm (pure address
            // remap, bit-identical output — mmq_nvfp4_w4a8.cu load_tiles_nvfp4_w4a8<is_rp>).
            // The W4A4 loader (mmq_fp4.cu load_tiles_nvfp4_nvfp4) reads 36B GGUF blocks only,
            // so an rp weight with W4A8 disabled falls through to the rp-ported int8 GEMM.
            // The split-plane layout has only a W4A8 loader. Its int8 MMA is native on sm_100a;
            // optional F8F4 uses the existing bit-identical plain-E4M3 rollback form there.
            GpuTensor::Quant { qtype, rp, .. } if *qtype == crate::QT_NVFP4 && *rp => {
                !cfg!(memra_portable_cuda)
                    && mmq_w4a8_enabled()
                    && w.in_features().is_multiple_of(64)
            }
            // GGUF-layout NVFP4: W4A8 stays the accuracy-safe default on both Blackwell families.
            // The new sm_100a tcgen05 W4A4 twin stays behind the EXISTING MEMRA_MMQ=1 opt-in until
            // real-B200 exactness and serving gates exist; unmeasured hardware behavior never
            // defaults on.
            GpuTensor::Quant { qtype, .. } if *qtype == crate::QT_NVFP4 => {
                !cfg!(memra_portable_cuda)
                    && (mmq_w4a8_enabled() || mmq_opt_in)
                    && w.in_features().is_multiple_of(64)
            }
            GpuTensor::Quant { qtype, .. }
                if *qtype == crate::QT_Q4_K || *qtype == crate::QT_Q5_K =>
            {
                (mmq_w4a8_enabled() || mmq_opt_in) && w.in_features().is_multiple_of(256)
            }
            // Q8_0 dense projections (35B attn/ssm/shexp): default ON, MEMRA_PP_Q8MMQ=0 reverts;
            // its own numeric config vs qmatvec_gemm_q8_0. in_f % 256 == 0: MMQ_ITER_K=256 loads
            // 8-block groups, so a non-multiple row would read a garbage weight tail (fp16 d bytes
            // can be NaN-pattern, and NaN * 0-padded-activation = NaN — the 26B ffn_down lesson).
            GpuTensor::Quant { qtype, .. } if *qtype == crate::QT_Q8_0 => {
                mmq_q8_enabled() && w.in_features().is_multiple_of(256)
            }
            // Q4_0 dense projections (gemma QAT ggufs): MEMRA_PP_Q4MMQ seam. Both weight layouts
            // (raw 18B blocks and the MEMRA_Q4RP split-plane repack) have loader arms. Same
            // in_f % 256 == 0 tail rule as Q8_0 (26B ffn_down in_f=2112 NaN'd on the %32 gate);
            // non-multiples fall back to the hand-rolled qmatvec_gemm_q4_0[_rp].
            GpuTensor::Quant { qtype, .. } if *qtype == crate::QT_Q4_0 => {
                mmq_q4_enabled() && w.in_features().is_multiple_of(256)
            }
            // IQ4_XS dense projections (KAT-Coder trunk): m>=16 prefill only — decode and
            // spec-verify (m<16) keep the qmatvec_iq4_XS_dp4a per-column program (the
            // kat-anomaly dispatch-parity law). Requires the dp4a fast path itself enabled:
            // MEMRA_IQ_FAST=0 (the Stage-A oracle rollback) must also kill this arm so the
            // rollback stays a full-path seam. in_f % 256: MMQ_ITER_K walks whole superblocks.
            GpuTensor::Quant { qtype, .. } if *qtype == crate::QT_IQ4_XS => {
                mmq_iq4xs_enabled()
                    && Self::iq_fast_enabled()
                    && w.in_features().is_multiple_of(256)
            }
            _ => false,
        }
    }

    /// Unified vendored-MMQ dispatch: routes to the NVFP4 or Q4_K/Q5_K launcher by qtype.
    /// Caller MUST have checked `mmq_supports(w)`. `x` is the RAW f32 activation.
    pub fn qmatvec_mmq(
        &self,
        w: &crate::model::GpuTensor,
        x: &CudaSlice<f32>,
        m: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        use crate::model::GpuTensor;
        let (in_f, out_f) = (w.in_features(), w.out_features());
        let GpuTensor::Quant {
            bytes,
            scale,
            qtype,
            rp,
            ..
        } = w
        else {
            return Err("qmatvec_mmq: not a Quant tensor".into());
        };
        // NVFP4 tile choice: W4A8 (accuracy-safe int8 pair, DEFAULT since the flip) vs W4A4
        // (mxf4nvf4 mma, explicit MEMRA_MMQ=1 speed/accuracy tradeoff). An rp weight ALWAYS takes
        // W4A8 — only its loader has the split-plane arm (pure address remap, bit-identical).
        // Explicit MEMRA_MMQ_W4A8=1 still overrides a simultaneous MEMRA_MMQ=1 (predecessor rule).
        let w4a8_explicit = std::env::var("MEMRA_MMQ_W4A8")
            .map(|v| v != "0")
            .unwrap_or(false);
        let use_w4a8 = nvfp4_use_w4a8(
            *rp,
            w4a8_explicit,
            mmq_w4a8_enabled(),
            std::env::var("MEMRA_MMQ").is_ok(),
        );
        match *qtype {
            // STAGE 2: the accuracy-safe int8 W4A8 MMQ tile (weight FP4->int8 dequant + q8_1
            // activation) — handles BOTH weight layouts (rp = A6 split-plane vs GGUF blocks).
            q if q == crate::QT_NVFP4 && use_w4a8 => {
                self.qmatvec_mmq_nvfp4_w4a8(bytes, x, m, in_f, out_f, *scale, *rp)
            }
            q if q == crate::QT_NVFP4 => self.qmatvec_mmq_nvfp4(bytes, x, m, in_f, out_f, *scale),
            q if q == crate::QT_Q4_K || q == crate::QT_Q5_K => {
                let mut y = self.qmatvec_mmq_q45k_raw(bytes, x, m, in_f, out_f, q)?;
                if *scale != 1.0 {
                    self.scale_inplace(&mut y, *scale, m * out_f)?;
                }
                Ok(y)
            }
            q if q == crate::QT_Q8_0 => {
                // wgmma arm (sm_90a, task 8): OPT-IN via MEMRA_WGMMA=1 — v0 measured 3845
                // vs MMQ 8692 tok/s pp512 (2026-07-26 N=5), so MMQ stays the default until
                // the pipelined wgmma wins. Reads the rp4 split-plane mirror + the engine's
                // q8_1 activation planes. Same numeric class as MMQ (exact s32 per 32-block,
                // one f32 fold per block, ascending K) — kernel-check tolerance-gated.
                if cfg!(memra_hopper_mma)
                    && out_f % 64 == 0
                    && crate::wgmma_gemm_enabled()
                    && let GpuTensor::Quant { rp4: Some(m4), .. } = w
                {
                    let (aq, ad) = self.quantize_q8_1(x, m, in_f)?;
                    let mut y = self.qmatvec_gemm_q8_0_wgmma_raw(m4, &aq, &ad, m, in_f, out_f)?;
                    if *scale != 1.0 {
                        self.scale_inplace(&mut y, *scale, m * out_f)?;
                    }
                    return Ok(y);
                }
                let mut y = self.qmatvec_mmq_q8_0_raw(bytes, x, m, in_f, out_f)?;
                if *scale != 1.0 {
                    self.scale_inplace(&mut y, *scale, m * out_f)?;
                }
                Ok(y)
            }
            q if q == crate::QT_Q4_0 => {
                let mut y = self.qmatvec_mmq_q4_0_raw(bytes, x, m, in_f, out_f, *rp)?;
                if *scale != 1.0 {
                    self.scale_inplace(&mut y, *scale, m * out_f)?;
                }
                Ok(y)
            }
            q if q == crate::QT_IQ4_XS => {
                let GpuTensor::Quant { row_bytes, .. } = w else {
                    unreachable!()
                };
                let mut y = self.qmatvec_mmq_iq4xs_raw(bytes, x, m, in_f, out_f, *row_bytes)?;
                if *scale != 1.0 {
                    self.scale_inplace(&mut y, *scale, m * out_f)?;
                }
                Ok(y)
            }
            q => Err(format!("qmatvec_mmq: unsupported qtype {q}").into()),
        }
    }

    /// Bare IQ4_XS dense MMQ launch (no macro-scale) — also the kernel_check gate entry.
    pub fn qmatvec_mmq_iq4xs_raw(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        row_bytes: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        assert!(
            in_f.is_multiple_of(256),
            "MMQ IQ4_XS requires in_f % 256 == 0, got {in_f}"
        );
        let act_bytes = unsafe { memra_mmq_iq_experts_act_bytes(in_f as i32, m as i32) };
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        let mut y = self.alloc_uninit::<f32>(m * out_f)?;
        {
            let stream = self.gpu.stream();
            let (w_p, _gw) = bytes.device_ptr(&stream);
            let (x_p, _gx) = x.device_ptr(&stream);
            let (y_p, _gy) = y.device_ptr_mut(&stream);
            let (s_p, _gs) = scratch.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_mmq_iq4xs_dense(
                    w_p as *const core::ffi::c_void,
                    x_p as *const f32,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    m as i32,
                    row_bytes as i64,
                    s_p as *mut core::ffi::c_void,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_mmq_iq4xs_dense rc={rc}").into());
            }
        }
        Ok(y)
    }

    /// Bare Q4_K/Q5_K MMQ launch (no macro-scale) — also the kernel_check accuracy-gate entry.
    /// Conventional xy-tiling only (the vendored stream-K arm — MEMRA_MMQ_STREAMK — was removed
    /// 2026-07-08: 1.11x per-GEMM but its k-split f32 reorder flipped the model argmax gate;
    /// rig5090.jsonl 2026-07-03 has the record).
    pub fn qmatvec_mmq_q45k_raw(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        qtype: i32,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        assert!(
            in_f.is_multiple_of(256),
            "MMQ Q4_K/Q5_K requires in_f % 256 == 0, got {in_f}"
        );
        let act_bytes = unsafe { memra_mmq_q45k_act_bytes(in_f as i32, m as i32) };
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        let mut y = self.alloc_uninit::<f32>(m * out_f)?;
        {
            let stream = self.gpu.stream();
            let (w_p, _gw) = bytes.device_ptr(&stream);
            let (x_p, _gx) = x.device_ptr(&stream);
            let (y_p, _gy) = y.device_ptr_mut(&stream);
            let (s_p, _gs) = scratch.device_ptr_mut(&stream);
            let launcher = if qtype == crate::QT_Q4_K {
                memra_mmq_q4_K
            } else {
                memra_mmq_q5_K
            };
            let rc = unsafe {
                launcher(
                    w_p as *const core::ffi::c_void,
                    x_p as *const f32,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    m as i32,
                    s_p as *mut core::ffi::c_void,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_mmq_q45k(qtype={qtype}) rc={rc}").into());
            }
        }
        Ok(y)
    }

    /// Bare Q8_0 int8-MMA MMQ launch (no macro-scale) — the kernel_check accuracy-gate entry and
    /// the `qmatvec_mmq` dispatch body. Conventional xy-tiling only (no stream-K / fixup scratch).
    pub fn qmatvec_mmq_q8_0_raw(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        assert!(
            in_f.is_multiple_of(32),
            "MMQ Q8_0 requires in_f % 32 == 0, got {in_f}"
        );
        let act_bytes = unsafe { memra_mmq_q8_0_act_bytes(in_f as i32, m as i32) };
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        let mut y = self.alloc_uninit::<f32>(m * out_f)?;
        {
            let stream = self.gpu.stream();
            let (w_p, _gw) = bytes.device_ptr(&stream);
            let (x_p, _gx) = x.device_ptr(&stream);
            let (y_p, _gy) = y.device_ptr_mut(&stream);
            let (s_p, _gs) = scratch.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_mmq_q8_0(
                    w_p as *const core::ffi::c_void,
                    x_p as *const f32,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    m as i32,
                    s_p as *mut core::ffi::c_void,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_mmq_q8_0 rc={rc}").into());
            }
        }
        Ok(y)
    }

    /// Accumulator-instrument bytes for a pre-quantized block_q8_1_mmq activation buffer
    /// (cu/mmq_q8_0_f32acc.cu). The caller synthesizes that buffer itself — see `accprobe_gemm`.
    pub fn accprobe_act_bytes(&self, in_f: usize, m: usize) -> usize {
        unsafe { memra_accprobe_act_bytes(in_f as i32, m as i32) }
    }

    /// Run one arm of the Q1 accumulator instrument. `f32acc=false` is the Q8_0 MMQ floor's GEMM
    /// verbatim (s32 accumulate); `f32acc=true` is the byte-identical kernel with the f8f6f4 f32
    /// accumulate. `act_q` is a PRE-QUANTIZED block_q8_1_mmq buffer of at least
    /// `accprobe_act_bytes(in_f, m)` bytes — keeping the quantizer out of the timed region is the
    /// point, so this wrapper does not build it. Research instrument: the output is not a numeric
    /// claim.
    pub fn accprobe_gemm(
        &self,
        w_q8_0: &CudaSlice<u8>,
        act_q: &CudaSlice<u8>,
        m: usize,
        in_f: usize,
        out_f: usize,
        f32acc: bool,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        assert!(
            in_f.is_multiple_of(32),
            "accprobe requires in_f % 32 == 0, got {in_f}"
        );
        assert!(
            act_q.len() >= self.accprobe_act_bytes(in_f, m),
            "accprobe act_q too small: {} < {}",
            act_q.len(),
            self.accprobe_act_bytes(in_f, m)
        );
        let mut y = self.alloc_uninit::<f32>(m * out_f)?;
        {
            let stream = self.gpu.stream();
            let (w_p, _gw) = w_q8_0.device_ptr(&stream);
            let (a_p, _ga) = act_q.device_ptr(&stream);
            let (y_p, _gy) = y.device_ptr_mut(&stream);
            let f = if f32acc {
                memra_accprobe_gemm_f32
            } else {
                memra_accprobe_gemm_s32
            };
            let rc = unsafe {
                f(
                    w_p as *const core::ffi::c_void,
                    a_p as *const core::ffi::c_void,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    m as i32,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                let arm = if f32acc { "f32" } else { "s32" };
                return Err(format!("memra_accprobe_gemm_{arm} rc={rc}").into());
            }
        }
        Ok(y)
    }

    /// Open a quantize-once sharing window for the NEXT activation (quantize-once seam): sibling
    /// Q4_0 MMQ matmuls on the SAME input (q/k/v; gate/up) quantize its D4 scratch once. The
    /// window lasts as long as the returned guard: hold it across the siblings only, while the
    /// shared input stays alive, so its address can neither change nor be recycled inside the
    /// window. A hit requires the open window's epoch AND the same (ptr, m, in_f); with no
    /// window open the cache is neither read nor filled.
    pub fn mmq_act_begin(&self) -> MmqActWindow {
        use std::sync::atomic::Ordering;
        let epoch = MMQ_ACT_EPOCH.fetch_add(1, Ordering::Relaxed) + 1;
        *MMQ_ACT_SLOT.lock().unwrap() = None;
        MMQ_ACT_OPEN.store(epoch, Ordering::Relaxed);
        MmqActWindow { epoch }
    }

    /// Bare Q4_0 int8-MMA MMQ launch (no macro-scale) — the kernel_check accuracy-gate entry and
    /// the `qmatvec_mmq` dispatch body. `rp` selects the weight layout (MEMRA_Q4RP split-plane vs
    /// raw ggml 18B blocks) — pure address remap, bit-identical output.
    pub fn qmatvec_mmq_q4_0_raw(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        rp: bool,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering;
        assert!(
            in_f.is_multiple_of(32),
            "MMQ Q4_0 requires in_f % 32 == 0, got {in_f}"
        );
        let mut y = self.alloc_uninit::<f32>(m * out_f)?;
        let stream = self.gpu.stream();
        let (x_p, _gx) = x.device_ptr(&stream);
        let open = MMQ_ACT_OPEN.load(Ordering::Relaxed);
        // quantize-once: inside an open window, reuse its scratch when the SAME activation
        // comes back. Outside a window every call quantizes into its own scratch.
        let mut slot = MMQ_ACT_SLOT.lock().unwrap();
        let hit = open != 0
            && matches!(&*slot,
                Some((e, p, mm, inf, _)) if *e == open && *p == x_p && *mm == m && *inf == in_f);
        let unshared: CudaSlice<u8>;
        let scratch = if hit {
            &slot.as_ref().unwrap().4
        } else {
            let act_bytes = unsafe { memra_mmq_q4_0_act_bytes(in_f as i32, m as i32) };
            let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
            {
                let (s_p, _gs) = scratch.device_ptr_mut(&stream);
                let rc = unsafe {
                    memra_mmq_q4_0_quant_act(
                        x_p as *const f32,
                        s_p as *mut core::ffi::c_void,
                        in_f as i32,
                        m as i32,
                        stream.cu_stream() as *mut core::ffi::c_void,
                    )
                };
                if rc != 0 {
                    return Err(
                        format!("memra_mmq_q4_0_quant_act(in_f={in_f}, m={m}) rc={rc}").into(),
                    );
                }
            }
            if open != 0 {
                *slot = Some((open, x_p, m, in_f, scratch));
                &slot.as_ref().unwrap().4
            } else {
                unshared = scratch;
                &unshared
            }
        };
        {
            let (w_p, _gw) = bytes.device_ptr(&stream);
            let (y_p, _gy) = y.device_ptr_mut(&stream);
            let (s_p, _gs) = scratch.device_ptr(&stream);
            // Stream-k arm (DEFAULT since 2026-07-23; MEMRA_MMQ_SK=0 reverts to xy-tiling):
            // small-batch tail-wave fix — the sk entry itself falls back to (bit-identical)
            // tiling at >=90% wave efficiency. Band-class fold order below that. Gate: 12B
            // pp512 +3.3% (1.005x vs llama), pp1736 +1.0%; 31B +0.5%; D512 sentinel MATCH.
            //
            // SPEC-SERVING FLIP (2026-07-27, the f16pv/wkv acceptance-law pattern): with
            // MEMRA_DRAFT set, big dense models force tiling while MoE/small models defer
            // to the fail-closed TILE form. The former shape-timing autotune was removed 2026-08-14:
            // its per-process timing coin selected different fold orders on independent
            // boots. On the measured 82-SM 5090, TILE is both faster and higher-acceptance
            // for the 26B depth cell. Every other hardware class requires its own gate
            // before selecting SK without an explicit form override.
            // MEMRA_MMQ_SK controls entry and MEMRA_MMQ_SK_FORM pins the numerical form.
            // HOPPER DEFAULT OFF (2026-07-31, #23): on sm_90a the SK arm computes WRONG
            // values for the 26B a4b's non-rp Q4_0 shapes once the prefill width crosses
            // 256 (prefill argmax garbage, maxdiff ~10; MEMRA_MMQ_SK=0 -> MATCH,
            // one-variable kill x confirmed on-box). The SK split/fixup is SM-count
            // dependent (132 vs 170) — until the kernel is
            // fixed for that class, Hopper fails CLOSED to the bit-identical xy-tiling
            // (cost on the healthy models: g12 -1.4%, g31 -0.6% prefill, N=3 on-box).
            // sm_120a keeps the SK entry on (rig-divergence law). MEMRA_MMQ_SK=1 forces
            // entry; MEMRA_MMQ_SK_FORM=sk forces the actual SK numerical form.
            static SK_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let sk = match crate::NumericProfile::current().mmq_sk_force {
                0 => false,
                1 => true,
                _ => *SK_ON.get_or_init(|| {
                    std::env::var("MEMRA_MMQ_SK")
                        .map(|v| v != "0")
                        .unwrap_or(!cfg!(memra_hopper_mma))
                }),
            };
            let rc = if sk {
                let mut fx = MMQ_FIXUP_SLOT.lock().unwrap();
                if fx.is_none() {
                    let nb = unsafe { memra_mmq_q4_0_fixup_bytes() };
                    *fx = Some(self.alloc_uninit::<u8>(nb)?);
                }
                let (f_p, _gf) = fx.as_mut().unwrap().device_ptr_mut(&stream);
                unsafe {
                    memra_mmq_q4_0_gemm_sk(
                        w_p as *const core::ffi::c_void,
                        s_p as *const core::ffi::c_void,
                        y_p as *mut f32,
                        f_p as *mut core::ffi::c_void,
                        in_f as i32,
                        out_f as i32,
                        m as i32,
                        stream.cu_stream() as *mut core::ffi::c_void,
                        rp as i32,
                    )
                }
            } else {
                unsafe {
                    memra_mmq_q4_0_gemm(
                        w_p as *const core::ffi::c_void,
                        s_p as *const core::ffi::c_void,
                        y_p as *mut f32,
                        in_f as i32,
                        out_f as i32,
                        m as i32,
                        stream.cu_stream() as *mut core::ffi::c_void,
                        rp as i32,
                    )
                }
            };
            if rc != 0 {
                return Err(format!(
                    "memra_mmq_q4_0_gemm(rp={rp}, in_f={in_f}, out_f={out_f}, m={m}, wbytes={}) rc={rc}",
                    bytes.len()
                )
                .into());
            }
        }
        Ok(y)
    }

    /// Run the vendored NVFP4 MMQ prefill GEMM from raw weight bytes + f32 activation.
    /// y[m, out_f] = x[m, in_f] @ W^T. The per-tensor NVFP4 macro-scale is FOLDED into the MMQ
    /// write-back epilogue (was a separate scale_inplace launch + full y round-trip per matmul).
    /// Same elementwise multiply -> bit-identical to the two-launch form.
    /// `x` is the RAW f32 activation (the launcher quantizes it to block_fp4_mmq internally).
    pub fn qmatvec_mmq_nvfp4(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        scale: f32,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        self.qmatvec_mmq_nvfp4_scaled(bytes, x, m, in_f, out_f, scale)
    }

    /// Bare MMQ launch (no macro-scale) — for the kernel_check accuracy gate.
    pub fn qmatvec_mmq_nvfp4_raw(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        self.qmatvec_mmq_nvfp4_scaled(bytes, x, m, in_f, out_f, 1.0)
    }

    /// Bare MMQ launch on the PRE-PORT activation quantizer (per-sub-block UE4M3 scale only, no
    /// per-token row amax). The numeric oracle for the two-level quantizer: kernel-check runs both
    /// and reports the accuracy delta, so the port's value is measured rather than asserted.
    pub fn qmatvec_mmq_nvfp4_raw_v1(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        self.qmatvec_mmq_nvfp4_inner(bytes, x, m, in_f, out_f, 1.0, false, 0)
    }

    /// Bare MMQ launch with an explicit residual-channel count — for the kernel-check k sweep.
    pub fn qmatvec_mmq_nvfp4_raw_res(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        residual_k: i32,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        self.qmatvec_mmq_nvfp4_inner(bytes, x, m, in_f, out_f, 1.0, true, residual_k)
    }

    fn qmatvec_mmq_nvfp4_scaled(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        scale: f32,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        self.qmatvec_mmq_nvfp4_inner(bytes, x, m, in_f, out_f, scale, true, mmq_residual_k())
    }

    #[allow(clippy::too_many_arguments)] // allow: the parameter list mirrors the kernel/FFI/call contract; bundling into a struct is a refactor, not a lint fix
    fn qmatvec_mmq_nvfp4_inner(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        scale: f32,
        per_token_scale: bool,
        residual_k: i32,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        assert!(
            in_f.is_multiple_of(64),
            "MMQ NVFP4 requires in_f % 64 == 0, got {in_f}"
        );
        let act_bytes = unsafe { memra_mmq_nvfp4_act_bytes(in_f as i32, m as i32) };
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        let mut y = self.alloc_uninit::<f32>(m * out_f)?;
        {
            let stream = self.gpu.stream();
            let (w_p, _gw) = bytes.device_ptr(&stream);
            let (x_p, _gx) = x.device_ptr(&stream);
            let (y_p, _gy) = y.device_ptr_mut(&stream);
            let (s_p, _gs) = scratch.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_mmq_nvfp4_ex2(
                    w_p as *const core::ffi::c_void,
                    x_p as *const f32,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    m as i32,
                    s_p as *mut core::ffi::c_void,
                    stream.cu_stream() as *mut core::ffi::c_void,
                    scale,
                    per_token_scale as i32,
                    residual_k,
                )
            };
            if rc != 0 {
                return Err(format!("memra_mmq_nvfp4_ex2 rc={rc}").into());
            }
        }
        Ok(y)
    }

    /// STAGE 2 W4A8 MMQ NVFP4: same tile as the W4A4 path, but weight FP4 is LUT-dequantized to
    /// int8 at tile-load and the activation stays q8_1 int8 — the accuracy-safe rung. Macro-scale
    /// folded into the write-back epilogue (bit-identical to a post-matmul scale_inplace).
    /// `rp` selects the weight layout (A6 split-plane vs GGUF blocks) — bit-identical output.
    #[allow(clippy::too_many_arguments)] // allow: the parameter list mirrors the kernel/FFI/call contract; bundling into a struct is a refactor, not a lint fix
    pub fn qmatvec_mmq_nvfp4_w4a8(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        scale: f32,
        rp: bool,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        self.qmatvec_mmq_nvfp4_w4a8_scaled(bytes, x, m, in_f, out_f, scale, rp)
    }

    /// Bare W4A8 MMQ launch (no macro-scale, GGUF layout) — for the kernel_check accuracy gate.
    pub fn qmatvec_mmq_nvfp4_w4a8_raw(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        self.qmatvec_mmq_nvfp4_w4a8_scaled(bytes, x, m, in_f, out_f, 1.0, false)
    }

    /// Bare W4A8 MMQ launch on an A6 split-plane repacked weight — the rp-loader bit-identity gate
    /// compares this against `qmatvec_mmq_nvfp4_w4a8_raw` on the same weight.
    pub fn qmatvec_mmq_nvfp4_w4a8_raw_rp(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        self.qmatvec_mmq_nvfp4_w4a8_scaled(bytes, x, m, in_f, out_f, 1.0, true)
    }

    /// Whether the NVFP4 W4A8 prefill entry runs the F8F4 tile on this process's device:
    /// `MEMRA_MMQ_F8F4` of `1`/`0` decides, unset follows the device (on for GB10). Gates
    /// that judge the entry read this, so they apply the band of the tile that actually runs.
    pub fn mmq_f8f4_route(&self) -> bool {
        static F8F4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *F8F4.get_or_init(|| {
            f8f4_route_on(
                std::env::var("MEMRA_MMQ_F8F4").ok().as_deref(),
                env!("MEMRA_BUILT_CUDA_ARCH") == "120a"
                    && self.hardware_profile.engine.f8f4_prefill_default,
            )
        })
    }

    /// Whether an F8F4 GEMM of `m` rows, `in_f` inputs and `out_f` outputs runs the v2 tile (per-call
    /// weight image, cp.async/ldmatrix mainloop, grouped raster), which is bit-identical to the
    /// v1 tile (kernel-check `MMQ-F8F4-V2`). `MEMRA_MMQ_F8F4_V2` of `1`/`0` decides the route,
    /// unset follows the device (on for GB10, research/gb10-prefill-20261106); the route then
    /// applies from `F8F4_V2_MIN_ROWS` rows, where the image pass pays for itself, and only for
    /// in_f % 256 == 0, for shapes whose image fits the kernel's limits (`f8f4_v2_kernel_shape_ok`).
    pub fn f8f4_v2_on(&self, in_f: usize, out_f: usize, m: usize) -> bool {
        static V2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let route = *V2.get_or_init(|| {
            f8f4_route_on(
                std::env::var("MEMRA_MMQ_F8F4_V2").ok().as_deref(),
                env!("MEMRA_BUILT_CUDA_ARCH") == "120a"
                    && self.hardware_profile.engine.f8f4_prefill_default,
            )
        });
        route && f8f4_v2_shape_ok(in_f, out_f, m)
    }

    /// Whether a v2 F8F4 GEMM runs the v3 mainloop: the same tile, smem layout, raster and
    /// epilogues fed by TMA under mbarriers (bit-identical; kernel-check `MMQ-F8F4-V2` runs both
    /// mainloops against v1). `MEMRA_MMQ_F8F4_V3` of `1`/`0` decides, unset follows the device like
    /// v2 (on for GB10, research/gb10-prefill-20261106/GEMM-V3-DESIGN.md). `set_f8f4_v3_force`
    /// overrides it for kernel-check's forced arms.
    pub fn f8f4_v3_on(&self) -> bool {
        match F8F4_V3_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return false,
            2 => return true,
            _ => {}
        }
        static V3: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V3.get_or_init(|| {
            f8f4_route_on(
                std::env::var("MEMRA_MMQ_F8F4_V3").ok().as_deref(),
                env!("MEMRA_BUILT_CUDA_ARCH") == "120a"
                    && self.hardware_profile.engine.f8f4_prefill_default,
            )
        })
    }

    /// The `v3` argument of the v2 GEMM entries: 0 runs the v2 mainloop, 1 the v3 mainloop (v2 when
    /// a tensor map cannot be encoded, same bits), 2 the v3 mainloop or an error. kernel-check's
    /// forced-on arm passes 2, so a silent fallback cannot make it test v2 twice.
    fn f8f4_v3_arg(&self) -> i32 {
        if F8F4_V3_FORCE.load(std::sync::atomic::Ordering::Relaxed) == 2 {
            2
        } else {
            self.f8f4_v3_on() as i32
        }
    }

    /// kernel-check: force the v3 mainloop on (`Some(true)`), off (`Some(false)`), or back to the
    /// route (`None`) for every following v2 GEMM in this process.
    pub fn set_f8f4_v3_force(&self, force: Option<bool>) {
        let v = match force {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        F8F4_V3_FORCE.store(v, std::sync::atomic::Ordering::Relaxed);
    }

    /// Quantize `x` ([m, in_f] f32) for the F8F4 GEMM: the block_e4m3_mmq layout for v1, the
    /// v2 layout for v2 (the same e4m3 bytes and scales either way).
    pub(crate) fn f8f4_quantize(
        &self,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        v2: bool,
    ) -> Result<CudaSlice<u8>, Box<dyn std::error::Error>> {
        let bytes = unsafe {
            if v2 {
                memra_mmq_nvfp4_f8f4_v2_act_bytes(in_f as i32, m as i32)
            } else {
                memra_mmq_nvfp4_w4a8_act_bytes(in_f as i32, m as i32)
            }
        };
        let mut s = self.alloc_uninit::<u8>(bytes)?;
        let rq = {
            let stream = self.gpu.stream();
            let (x_p, _gx) = x.device_ptr(&stream);
            let (s_p, _gs) = s.device_ptr_mut(&stream);
            let st = stream.cu_stream() as *mut core::ffi::c_void;
            unsafe {
                if v2 {
                    memra_mmq_nvfp4_f8f4_v2_quantize_act(
                        x_p as *const f32,
                        s_p as *mut core::ffi::c_void,
                        in_f as i32,
                        m as i32,
                        in_f as i64,
                        st,
                    )
                } else {
                    // The v1 quantizer reports no code; its launch error surfaces at the GEMM's
                    // cudaGetLastError (2000+e), as in memra_mmq_nvfp4_f8f4.
                    memra_mmq_nvfp4_f8f4_quantize_act(
                        x_p as *const f32,
                        s_p as *mut core::ffi::c_void,
                        in_f as i32,
                        m as i32,
                        in_f as i64,
                        st,
                    );
                    0
                }
            }
        };
        if rq != 0 {
            return Err(format!("F8F4 quantize (v2={v2}) rc={rq}").into());
        }
        Ok(s)
    }

    /// The F8F4 GEMM on an activation `f8f4_quantize` (or a silu twin) wrote in layout `v2`.
    /// v2 folds the weight into a pooled per-call image first.
    #[allow(clippy::too_many_arguments)] // allow: mirrors the FFI launch contract
    fn f8f4_gemm_preq(
        &self,
        bytes: &CudaSlice<u8>,
        act: &CudaSlice<u8>,
        m: usize,
        in_f: usize,
        out_f: usize,
        scale: f32,
        rp: bool,
        v2: bool,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let mut y = self.alloc_uninit::<f32>(m * out_f)?;
        let mut img = if v2 {
            let n = unsafe { memra_mmq_nvfp4_f8f4_v2_img_bytes(in_f as i32, out_f as i32) };
            Some(self.alloc_uninit::<u8>(n)?)
        } else {
            None
        };
        let rc = {
            let stream = self.gpu.stream();
            let (w_p, _gw) = bytes.device_ptr(&stream);
            let (s_p, _gs) = act.device_ptr(&stream);
            let (y_p, _gy) = y.device_ptr_mut(&stream);
            let st = stream.cu_stream() as *mut core::ffi::c_void;
            match img.as_mut() {
                Some(img) => {
                    let (i_p, _gi) = img.device_ptr_mut(&stream);
                    unsafe {
                        memra_mmq_nvfp4_f8f4_v2_preq(
                            w_p as *const core::ffi::c_void,
                            s_p as *const core::ffi::c_void,
                            y_p as *mut f32,
                            in_f as i32,
                            out_f as i32,
                            m as i32,
                            i_p as *mut core::ffi::c_void,
                            st,
                            scale,
                            rp as i32,
                            self.f8f4_v3_arg(),
                        )
                    }
                }
                None => unsafe {
                    memra_mmq_nvfp4_f8f4_preq(
                        w_p as *const core::ffi::c_void,
                        s_p as *const core::ffi::c_void,
                        y_p as *mut f32,
                        in_f as i32,
                        out_f as i32,
                        m as i32,
                        st,
                        scale,
                        rp as i32,
                    )
                },
            }
        };
        if rc != 0 {
            return Err(format!("F8F4 GEMM (v2={v2}) rc={rc}").into());
        }
        Ok(y)
    }

    /// The v2 GEMM of `f8f4_gemm_preq(.., v2 = true)` with the residual add in its epilogue: writes
    /// `[m, out_f]` f32 at `y_p` = the f32 at `res_p` + the GEMM output
    /// (`memra_mmq_nvfp4_f8f4_v2_preq_resid`). Both device pointers are on this stream, distinct
    /// and live for the call.
    #[allow(clippy::too_many_arguments)] // allow: mirrors the FFI launch contract
    pub(crate) fn f8f4_gemm_preq_resid_raw(
        &self,
        bytes: &CudaSlice<u8>,
        act: &CudaSlice<u8>,
        m: usize,
        in_f: usize,
        out_f: usize,
        scale: f32,
        rp: bool,
        res_p: u64,
        y_p: u64,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let n = unsafe { memra_mmq_nvfp4_f8f4_v2_img_bytes(in_f as i32, out_f as i32) };
        let mut img = self.alloc_uninit::<u8>(n)?;
        let rc = {
            let stream = self.gpu.stream();
            let (w_p, _gw) = bytes.device_ptr(&stream);
            let (s_p, _gs) = act.device_ptr(&stream);
            let (i_p, _gi) = img.device_ptr_mut(&stream);
            unsafe {
                memra_mmq_nvfp4_f8f4_v2_preq_resid(
                    w_p as *const core::ffi::c_void,
                    s_p as *const core::ffi::c_void,
                    res_p as *const f32,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    m as i32,
                    i_p as *mut core::ffi::c_void,
                    stream.cu_stream() as *mut core::ffi::c_void,
                    scale,
                    rp as i32,
                    self.f8f4_v3_arg(),
                )
            }
        };
        if rc != 0 {
            return Err(format!("F8F4 v2 GEMM residual epilogue rc={rc}").into());
        }
        Ok(())
    }

    /// kernel-check `MMQ-F8F4-V2-RESID`: `res + W x` through the residual epilogue (`fused`) or
    /// the plain v2 GEMM then `add` (bare weight in layout `rp`, macro-scale `scale`).
    #[allow(clippy::too_many_arguments)] // allow: mirrors the FFI launch contract
    pub fn f8f4_v2_resid_arm_raw(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        res: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        scale: f32,
        rp: bool,
        fused: bool,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        if !f8f4_v2_kernel_shape_ok(in_f, out_f, m) {
            return Err(format!("F8F4 v2 refuses shape in_f={in_f} out_f={out_f} m={m}").into());
        }
        let act = self.f8f4_quantize(x, m, in_f, true)?;
        if !fused {
            let y = self.f8f4_gemm_preq(bytes, &act, m, in_f, out_f, scale, rp, true)?;
            let mut out = self.alloc_uninit::<f32>(m * out_f)?;
            self.add(res, &y, &mut out, m * out_f)?;
            return Ok(out);
        }
        let mut out = self.alloc_uninit::<f32>(m * out_f)?;
        let (r_p, o_p) = (self.addr_f32(res), self.addr_f32_mut(&mut out));
        self.f8f4_gemm_preq_resid_raw(bytes, &act, m, in_f, out_f, scale, rp, r_p, o_p)?;
        Ok(out)
    }

    /// Bare F8F4 GEMM with the tile forced (`v2` false = v1, true = v2), no macro-scale, for the
    /// kernel-check `MMQ-F8F4-V2` bit cells. `rp` selects the weight layout `bytes` is in.
    #[allow(clippy::too_many_arguments)] // allow: mirrors the FFI launch contract
    pub fn qmatvec_mmq_nvfp4_f8f4_arm_raw(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        rp: bool,
        v2: bool,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        if v2 && !f8f4_v2_kernel_shape_ok(in_f, out_f, m) {
            return Err(format!("F8F4 v2 refuses shape in_f={in_f} out_f={out_f} m={m}").into());
        }
        let act = self.f8f4_quantize(x, m, in_f, v2)?;
        self.f8f4_gemm_preq(bytes, &act, m, in_f, out_f, 1.0, rp, v2)
    }

    /// Fused-silu twin of `qmatvec_mmq_nvfp4_f8f4_arm_raw` (GGUF layout).
    #[allow(clippy::too_many_arguments)] // allow: mirrors the FFI launch contract
    pub fn qmatvec_mmq_nvfp4_f8f4_silu_arm_raw(
        &self,
        bytes: &CudaSlice<u8>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        v2: bool,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        if v2 && !f8f4_v2_kernel_shape_ok(in_f, out_f, m) {
            return Err(format!("F8F4 v2 refuses shape in_f={in_f} out_f={out_f} m={m}").into());
        }
        self.mmq_nvfp4_f8f4_silu_launch_arm(bytes, gate, up, m, in_f, out_f, 1.0, false, v2)
    }

    /// Whether `matmul_prefill(w, x, m)` runs the NVFP4 F8F4 MMQ entry for this weight, by the
    /// same conditions its dispatch applies: no A4 stamp, no FP8/f16/CUTLASS mirror (so every
    /// earlier arm declines), the MMQ row and width thresholds, `mmq_supports`, the W4A8 tile
    /// selection and the F8F4 route. Conservative: any doubt answers false and callers keep the
    /// ordinary path.
    pub fn f8f4_prefill_direct(&self, w: &crate::model::GpuTensor, m: usize) -> bool {
        use crate::model::GpuTensor;
        if crate::portable_mma_gated() || self.verify_exact_on() || m < 16 || !self.mmq_f8f4_route()
        {
            return false;
        }
        // A CUTLASS operand (cfg(memra_cutlass) builds only) can take the prefill GEMM instead.
        #[cfg(memra_cutlass)]
        if matches!(
            w,
            GpuTensor::Quant {
                cutlass: Some(_),
                ..
            }
        ) {
            return false;
        }
        let GpuTensor::Quant {
            qtype,
            rp,
            fp8,
            f16,
            a4,
            ..
        } = w
        else {
            return false;
        };
        let w4a8_explicit = std::env::var("MEMRA_MMQ_W4A8")
            .map(|v| v != "0")
            .unwrap_or(false);
        *qtype == crate::QT_NVFP4
            && fp8.is_none()
            && f16.is_none()
            && a4.is_none()
            && w.out_features() >= 128
            && w.in_features().is_multiple_of(64)
            && self.mmq_supports(w)
            && nvfp4_use_w4a8(
                *rp,
                w4a8_explicit,
                mmq_w4a8_enabled(),
                std::env::var("MEMRA_MMQ").is_ok(),
            )
    }

    /// Whether `matmul_prefill(w, x, m)` runs the F8F4 v2 tile: the entry `f8f4_prefill_direct`
    /// admits and the v2 route for its shape. Such a weight takes a seeded v2 activation scratch.
    pub fn f8f4_v2_direct(&self, w: &crate::model::GpuTensor, m: usize) -> bool {
        self.f8f4_prefill_direct(w, m) && self.f8f4_v2_on(w.in_features(), w.out_features(), m)
    }

    /// Whether `add_rms_norm_f8f4v2` can run at this width: warp-aligned 32-groups need
    /// ncols % 32 == 0 and a warp-multiple `rms_block()` (else callers keep `add_rms_norm`).
    pub fn add_rms_norm_f8f4v2_ok(ncols: usize) -> bool {
        ncols.is_multiple_of(32) && crate::rms_block().is_multiple_of(32)
    }

    /// `res = a + b`, `dst = rms_norm(res) * w` (the `add_rms_norm` values) and the F8F4 v2
    /// activation scratch of `dst` in one kernel (`add_rms_norm_e4m3v2_f32`), seeded for the next
    /// quantize-once scope over the buffer at `key_ptr` (the one the following GEMM group reads). `dst = None`
    /// skips the f32 norm output; only a caller whose every consumer takes the seeded scratch may
    /// pass it. `q8` also writes the activation's `quantize_q8_1` pair into the seed (for dp4a
    /// projections of the group). Bit-identical to `add_rms_norm` then
    /// `memra_mmq_nvfp4_f8f4_v2_quantize_act` and `quantize_q8_1` (kernel-check
    /// `ADD-RMS-NORM-E4M3V2`).
    #[allow(clippy::too_many_arguments)] // allow: mirrors add_rms_norm plus the seed key
    pub fn add_rms_norm_f8f4v2(
        &self,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        res: &mut CudaSlice<f32>,
        dst: Option<&mut CudaSlice<f32>>,
        key_ptr: u64,
        q8: bool,
        ncols: usize,
        nrows: usize,
        eps: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.norm_f8f4v2_launch(a, Some((b, res)), w, dst, key_ptr, q8, ncols, nrows, eps)
    }

    /// `add_rms_norm_f8f4v2` on a residual `x` another kernel already wrote (the v2 GEMM's
    /// residual epilogue): the same `dst`, seed and q8 pair as `add_rms_norm_f8f4v2(a, b, ..)`
    /// for any `a + b == x` (`rms_norm_e4m3v2_f32`; kernel-check `ADD-RMS-NORM-E4M3V2`).
    #[allow(clippy::too_many_arguments)] // allow: mirrors add_rms_norm_f8f4v2
    pub fn rms_norm_f8f4v2(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        dst: Option<&mut CudaSlice<f32>>,
        key_ptr: u64,
        q8: bool,
        ncols: usize,
        nrows: usize,
        eps: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.norm_f8f4v2_launch(x, None, w, dst, key_ptr, q8, ncols, nrows, eps)
    }

    #[allow(clippy::too_many_arguments)] // allow: the two norm entries' shared launch
    #[allow(clippy::type_complexity)] // allow: the optional (b, res) pair of the add form
    fn norm_f8f4v2_launch(
        &self,
        a: &CudaSlice<f32>,
        add: Option<(&CudaSlice<f32>, &mut CudaSlice<f32>)>,
        w: &CudaSlice<f32>,
        dst: Option<&mut CudaSlice<f32>>,
        key_ptr: u64,
        q8: bool,
        ncols: usize,
        nrows: usize,
        eps: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let bd = crate::rms_block();
        if !ncols.is_multiple_of(32) || !bd.is_multiple_of(32) {
            return Err(format!(
                "add_rms_norm_f8f4v2 needs ncols % 32 == 0 and a warp-multiple block, got {ncols}/{bd}"
            )
            .into());
        }
        let bytes = unsafe { memra_mmq_nvfp4_f8f4_v2_act_bytes(ncols as i32, nrows as i32) };
        let mut scratch = self.alloc_uninit::<u8>(bytes)?;
        let tp: i64 = (nrows as i64 + 255) / 256 * 256;
        let dst_ptr: u64 = match dst {
            Some(d) => self.addr_f32(d),
            None => 0,
        };
        let q8_pair = if q8 {
            Some((
                self.alloc_uninit::<i8>(nrows * ncols)?,
                self.alloc_uninit::<f32>(nrows * (ncols / 32))?,
            ))
        } else {
            None
        };
        let (q8_ptr, q8d_ptr): (u64, u64) = match q8_pair.as_ref() {
            Some((q, d)) => {
                let s = self.gpu.stream();
                let (pq, _gq) = q.device_ptr(&s);
                let (pd, _gd) = d.device_ptr(&s);
                (pq, pd)
            }
            None => (0, 0),
        };
        use cudarc::driver::PushKernelArg;
        let (nc, nr, e) = (ncols as i32, nrows as i32, eps);
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (nrows as u32, 1, 1),
            block_dim: (bd, 1, 1),
            shared_mem_bytes: 0,
        };
        {
            let s = self.gpu.stream();
            match add {
                Some((b, res)) => {
                    let f = self.func("add_rms_norm_e4m3v2_f32");
                    let mut lb = s.launch_builder(&f);
                    lb.arg(a)
                        .arg(b)
                        .arg(w)
                        .arg(&mut *res)
                        .arg(&dst_ptr)
                        .arg(&mut scratch)
                        .arg(&q8_ptr)
                        .arg(&q8d_ptr)
                        .arg(&nc)
                        .arg(&nr)
                        .arg(&tp)
                        .arg(&e);
                    unsafe {
                        lb.launch(cfg)?;
                    }
                }
                None => {
                    let f = self.func("rms_norm_e4m3v2_f32");
                    let mut lb = s.launch_builder(&f);
                    lb.arg(a)
                        .arg(w)
                        .arg(&dst_ptr)
                        .arg(&mut scratch)
                        .arg(&q8_ptr)
                        .arg(&q8d_ptr)
                        .arg(&nc)
                        .arg(&nr)
                        .arg(&tp)
                        .arg(&e);
                    unsafe {
                        lb.launch(cfg)?;
                    }
                }
            }
        }
        *self.f8f4_act_seed.lock().unwrap() = Some(crate::F8f4ActGroup {
            x_ptr: key_ptr,
            in_f: ncols,
            m: nrows,
            scratch: Some(scratch),
            v2: true,
            q8: q8_pair,
            x_written: dst_ptr != 0,
            seeded_uses: 0,
        });
        Ok(())
    }

    /// The GDN gated RMSNorm (`gated_rmsnorm_zv`'s values, block 128) plus the F8F4 v2 activation
    /// of its [t, num_v * ncols] output in one kernel (`gated_rmsnorm_e4m3v2_f32`), seeded for the
    /// next quantize-once scope over the buffer at `key_ptr`. `dst = None` skips the f32 output.
    /// Bit-identical to `gated_rmsnorm_zv` then the v2 quantizer (kernel-check
    /// `GATED-RMSNORM-E4M3V2`).
    #[allow(clippy::too_many_arguments)] // allow: mirrors gated_rmsnorm_zv plus the seed key
    pub fn gated_rmsnorm_f8f4v2(
        &self,
        o: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        z: &cudarc::driver::CudaView<f32>,
        dst: Option<&mut CudaSlice<f32>>,
        key_ptr: u64,
        ncols: usize,
        num_v: usize,
        t: usize,
        eps: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use cudarc::driver::PushKernelArg;
        if !ncols.is_multiple_of(32) {
            return Err(format!("gated_rmsnorm_f8f4v2 needs ncols % 32 == 0, got {ncols}").into());
        }
        let in_f = ncols * num_v;
        let bytes = unsafe { memra_mmq_nvfp4_f8f4_v2_act_bytes(in_f as i32, t as i32) };
        let mut scratch = self.alloc_uninit::<u8>(bytes)?;
        let tp: i64 = (t as i64 + 255) / 256 * 256;
        let dst_ptr: u64 = match dst {
            Some(d) => self.addr_f32(d),
            None => 0,
        };
        let (nc, nv, nt, e) = (ncols as i32, num_v as i32, t as i32, eps);
        let f = self.func("gated_rmsnorm_e4m3v2_f32");
        // block 128: gated_rmsnorm_zv's, which fixes the reduction tree
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: ((num_v * t) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        {
            let s = self.gpu.stream();
            let mut lb = s.launch_builder(&f);
            lb.arg(o)
                .arg(w)
                .arg(z)
                .arg(&dst_ptr)
                .arg(&mut scratch)
                .arg(&nc)
                .arg(&nv)
                .arg(&nt)
                .arg(&tp)
                .arg(&e);
            unsafe {
                lb.launch(cfg)?;
            }
        }
        *self.f8f4_act_seed.lock().unwrap() = Some(crate::F8f4ActGroup {
            x_ptr: key_ptr,
            in_f,
            m: t,
            scratch: Some(scratch),
            v2: true,
            q8: None,
            x_written: dst_ptr != 0,
            seeded_uses: 0,
        });
        Ok(())
    }

    /// `gdn_scan_prefill` then `gated_rmsnorm_f8f4v2` with no f32 output, in one pass: the fused
    /// K4+K5 scan computes the gated RMSNorm of its chunk output and writes the ssm_out GEMM's
    /// F8F4 v2 activation itself (`gdn_chunk_state_output_norm_mma`), so `o` is never stored
    /// (research/gb10-prefill-20261106/GDN-OUTNORM-DESIGN.md). The same bytes, the same seed
    /// (keyed `key_ptr`, `x_written = false`), the same state. Only on `gdn_k45_norm_route(t)`;
    /// an error elsewhere. `n_head` is the value head count, the head row 128 wide.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_prefill_norm_f8f4v2(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        kb16_pre: Option<&CudaSlice<u8>>,
        qb16_pre: Option<&CudaSlice<u8>>,
        state_in: &CudaSlice<f32>,
        state_out: &mut CudaSlice<f32>,
        n_head: usize,
        t: usize,
        scale: f32,
        hk: usize,
        z: &cudarc::driver::CudaView<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        key_ptr: u64,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let in_f = 128 * n_head;
        let mut scratch = self.alloc_uninit::<u8>(Self::f8f4v2_act_bytes(in_f, t))?;
        self.gdn_scan_prefill_norm_f8f4v2_into(
            q,
            k,
            v,
            g,
            beta,
            kb16_pre,
            qb16_pre,
            state_in,
            state_out,
            n_head,
            t,
            scale,
            hk,
            z,
            w,
            eps,
            &mut scratch,
        )?;
        self.f8f4v2_seed_activation(key_ptr, in_f, t, scratch);
        Ok(())
    }

    /// Bytes of an F8F4 v2 activation of `rows` x `in_f` (the e4m3 values, then the scale plane).
    pub fn f8f4v2_act_bytes(in_f: usize, rows: usize) -> usize {
        unsafe { memra_mmq_nvfp4_f8f4_v2_act_bytes(in_f as i32, rows as i32) }
    }

    /// Seed the next quantize-once scope over the buffer at `key_ptr` with a written F8F4 v2
    /// activation (`scratch`, `rows` x `in_f`), as the seeded norm entries do; the f32 buffer
    /// itself is not written (`x_written` false).
    pub fn f8f4v2_seed_activation(
        &self,
        key_ptr: u64,
        in_f: usize,
        rows: usize,
        scratch: CudaSlice<u8>,
    ) {
        *self.f8f4_act_seed.lock().unwrap() = Some(crate::F8f4ActGroup {
            x_ptr: key_ptr,
            in_f,
            m: rows,
            scratch: Some(scratch),
            v2: true,
            q8: None,
            x_written: false,
            seeded_uses: 0,
        });
    }

    /// `gdn_scan_prefill_norm_f8f4v2` into a caller's activation buffer `vy` (at least
    /// `memra_mmq_nvfp4_f8f4_v2_act_bytes(128 * n_head, t)` bytes), no seed: kernel-check
    /// pre-fills it to prove every byte the norm writes is written.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_scan_prefill_norm_f8f4v2_into(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        kb16_pre: Option<&CudaSlice<u8>>,
        qb16_pre: Option<&CudaSlice<u8>>,
        state_in: &CudaSlice<f32>,
        state_out: &mut CudaSlice<f32>,
        n_head: usize,
        t: usize,
        scale: f32,
        hk: usize,
        z: &cudarc::driver::CudaView<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        vy: &mut CudaSlice<u8>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.gdn_scan_prefill_norm_f8f4v2_at(
            q, k, v, g, beta, kb16_pre, qb16_pre, state_in, state_out, n_head, t, scale, hk, z, w,
            eps, vy, 0, t,
        )
    }

    /// `gdn_scan_prefill_norm_f8f4v2_into` for `t` rows that are rows `row0..row0 + t` of a
    /// `rows`-row activation in `vy` (at least `memra_mmq_nvfp4_f8f4_v2_act_bytes(128 * n_head,
    /// rows)` bytes): the two parts of a prime call the GDN state tap splits each write their rows
    /// of the call's one activation (the boundary tail fold). `z` is this part's `[t, 128 *
    /// n_head]` gate rows.
    #[allow(clippy::too_many_arguments)] // allow: the fused scan's operand set plus the activation rows it writes
    pub fn gdn_scan_prefill_norm_f8f4v2_at(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        kb16_pre: Option<&CudaSlice<u8>>,
        qb16_pre: Option<&CudaSlice<u8>>,
        state_in: &CudaSlice<f32>,
        state_out: &mut CudaSlice<f32>,
        n_head: usize,
        t: usize,
        scale: f32,
        hk: usize,
        z: &cudarc::driver::CudaView<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        vy: &mut CudaSlice<u8>,
        row0: usize,
        rows: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if !self.gdn_k45_norm_route(t) {
            return Err("gdn_scan_prefill_norm_f8f4v2 off the fused K4+K5 route".into());
        }
        let in_f = 128 * n_head;
        let bytes = Self::f8f4v2_act_bytes(in_f, rows);
        if row0 + t > rows || z.len() < t * in_f || w.len() < 128 || vy.len() < bytes {
            return Err(format!(
                "gdn_scan_prefill_norm_f8f4v2: rows {row0}+{t} of {rows}, z {} / w {} / vy {} short of [{t}, {in_f}] / 128 / {bytes}",
                z.len(),
                w.len(),
                vy.len()
            )
            .into());
        }
        // the epilogue reads z as float2
        if !self.addr_f32v(z).is_multiple_of(8) {
            return Err("gdn_scan_prefill_norm_f8f4v2: z is not 8-byte aligned".into());
        }
        self.gdn_scan_chunked_to(
            q,
            k,
            v,
            g,
            beta,
            kb16_pre,
            qb16_pre,
            state_in,
            state_out,
            crate::GdnScanOut::Norm {
                z,
                w,
                vy,
                eps,
                row0,
                rows,
            },
            n_head,
            t,
            scale,
            Self::gdn_chunk_size(),
            hk,
        )
    }

    /// The attention out-gate (`sigmoid` then `mul`'s values) plus the F8F4 v2 activation of the
    /// [t, in_f] product in one kernel (`sig_mul_e4m3v2_f32`), seeded for the next quantize-once
    /// scope over the buffer at `key_ptr`. `dst = None` skips the f32 product. Bit-identical to
    /// `sigmoid` + `mul` then the v2 quantizer (kernel-check `SIG-MUL-E4M3V2`).
    #[allow(clippy::too_many_arguments)] // allow: the gate inputs plus the seed key
    pub fn sig_mul_f8f4v2(
        &self,
        a: &CudaSlice<f32>,
        g: &CudaSlice<f32>,
        dst: Option<&mut CudaSlice<f32>>,
        key_ptr: u64,
        in_f: usize,
        t: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use cudarc::driver::PushKernelArg;
        if !in_f.is_multiple_of(32) {
            return Err(format!("sig_mul_f8f4v2 needs in_f % 32 == 0, got {in_f}").into());
        }
        let bytes = unsafe { memra_mmq_nvfp4_f8f4_v2_act_bytes(in_f as i32, t as i32) };
        let mut scratch = self.alloc_uninit::<u8>(bytes)?;
        let tp: i64 = (t as i64 + 255) / 256 * 256;
        let dst_ptr: u64 = match dst {
            Some(d) => self.addr_f32(d),
            None => 0,
        };
        let n = in_f * t;
        let (inf, nt) = (in_f as i32, t as i32);
        let f = self.func("sig_mul_e4m3v2_f32");
        let cfg = cudarc::driver::LaunchConfig {
            grid_dim: (n.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        {
            let s = self.gpu.stream();
            let mut lb = s.launch_builder(&f);
            lb.arg(a)
                .arg(g)
                .arg(&dst_ptr)
                .arg(&mut scratch)
                .arg(&inf)
                .arg(&nt)
                .arg(&tp);
            unsafe {
                lb.launch(cfg)?;
            }
        }
        *self.f8f4_act_seed.lock().unwrap() = Some(crate::F8f4ActGroup {
            x_ptr: key_ptr,
            in_f,
            m: t,
            scratch: Some(scratch),
            v2: true,
            q8: None,
            x_written: dst_ptr != 0,
            seeded_uses: 0,
        });
        Ok(())
    }

    /// kernel-check `ADD-RMS-NORM-E4M3V2`: the pending seed's scratch (taken), and the reference
    /// v2 quantize of an f32 activation.
    #[allow(clippy::type_complexity)] // allow: test hook returning the seed's parts as they are
    pub fn f8f4_take_seed(
        &self,
    ) -> Option<(
        Option<CudaSlice<u8>>,
        Option<(CudaSlice<i8>, CudaSlice<f32>)>,
    )> {
        self.f8f4_act_seed
            .lock()
            .unwrap()
            .take()
            .map(|g| (g.scratch, g.q8))
    }
    pub fn f8f4_quantize_v2_raw(
        &self,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
    ) -> Result<CudaSlice<u8>, Box<dyn std::error::Error>> {
        self.f8f4_quantize(x, m, in_f, true)
    }

    /// Whether the dense FFN (gate, up, down) runs as the fused gate/up silu launch then the down
    /// GEMM on its activation (`matmul_prefill_ffn_f8f4v2`): all three on the F8F4 v2 tile, gate
    /// and up of one shape and rp layout, nf % 32 == 0, the image of 2 * nf rows inside the
    /// kernel contract. `MEMRA_FFN_GATEUP_FUSE=0` keeps the two GEMMs and the fused-silu quantize.
    pub fn f8f4_ffn_fused_ok(
        &self,
        gate: &crate::model::GpuTensor,
        up: &crate::model::GpuTensor,
        down: &crate::model::GpuTensor,
        m: usize,
    ) -> bool {
        use crate::model::GpuTensor;
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("MEMRA_FFN_GATEUP_FUSE").as_deref() != Ok("0"));
        let (nf, in_f) = (gate.out_features(), gate.in_features());
        let same_rp = matches!((gate, up), (GpuTensor::Quant { rp: a, .. }, GpuTensor::Quant { rp: b, .. }) if a == b);
        on && same_rp
            && up.out_features() == nf
            && up.in_features() == in_f
            && down.in_features() == nf
            && nf.is_multiple_of(32)
            && self.f8f4_v2_direct(gate, m)
            && self.f8f4_v2_direct(up, m)
            && self.f8f4_v2_direct(down, m)
            && f8f4_v2_kernel_shape_ok(in_f, 2 * nf, m)
            && (m as u64) * (nf as u64) < (1u64 << 32)
    }

    /// `down(silu(gate(z)) * up(z))` for an FFN `f8f4_ffn_fused_ok` admits: z's v2 activation (the
    /// seed the fused norm left for `key_ptr`, else quantized from `z`), one fused gate/up launch
    /// writing the down GEMM's v2 activation, then the down GEMM. The same y bytes as the two
    /// GEMMs, `matmul_prefill_silu_f8f4` (kernel-check `MMQ-F8F4-V2-GATEUP`). `z_written`: whether
    /// `z` holds the f32 norm output (it may only be false when a seed for `key_ptr` exists).
    /// `resid = Some((res, dst))`: the down GEMM's residual epilogue writes `dst = res + down(..)`
    /// (the bits of this function's output then `add(res, y)`) and the call returns `None`.
    #[allow(clippy::type_complexity)] // allow: the optional (res, dst) pair of the epilogue
    #[allow(clippy::too_many_arguments)] // allow: the FFN's three weights, input and epilogue
    pub fn matmul_prefill_ffn_f8f4v2(
        &self,
        gate: &crate::model::GpuTensor,
        up: &crate::model::GpuTensor,
        down: &crate::model::GpuTensor,
        z: &CudaSlice<f32>,
        z_written: bool,
        m: usize,
        resid: Option<(&CudaSlice<f32>, &mut CudaSlice<f32>)>,
    ) -> Result<Option<CudaSlice<f32>>, Box<dyn std::error::Error>> {
        use crate::model::GpuTensor;
        let (
            GpuTensor::Quant {
                bytes: gb,
                scale: gs,
                rp: grp,
                ..
            },
            GpuTensor::Quant {
                bytes: ub,
                scale: us,
                ..
            },
            GpuTensor::Quant {
                bytes: db,
                scale: ds,
                rp: drp,
                ..
            },
        ) = (gate, up, down)
        else {
            return Err("matmul_prefill_ffn_f8f4v2: not Quant tensors".into());
        };
        let (in_f, nf, out_f) = (gate.in_features(), gate.out_features(), down.out_features());
        let key = self.addr_f32(z);
        let seed = self
            .f8f4_act_seed
            .lock()
            .unwrap()
            .take()
            .filter(|g| g.x_ptr == key && g.in_f == in_f && g.m == m && g.v2)
            .and_then(|g| g.scratch);
        let act = match seed {
            Some(a) => a,
            None if z_written => self.f8f4_quantize(z, m, in_f, true)?,
            None => {
                return Err(
                    "matmul_prefill_ffn_f8f4v2: no seeded activation for an unwritten z".into(),
                );
            }
        };
        let out_bytes = unsafe { memra_mmq_nvfp4_f8f4_v2_act_bytes(nf as i32, m as i32) };
        let mut act_out = self.alloc_uninit::<u8>(out_bytes)?;
        let img_bytes = unsafe { memra_mmq_nvfp4_f8f4_v2_img_bytes(in_f as i32, (2 * nf) as i32) };
        let mut img = self.alloc_uninit::<u8>(img_bytes)?;
        let rc = {
            let stream = self.gpu.stream();
            let (g_p, _g1) = gb.device_ptr(&stream);
            let (u_p, _g2) = ub.device_ptr(&stream);
            let (a_p, _g3) = act.device_ptr(&stream);
            let (o_p, _g4) = act_out.device_ptr_mut(&stream);
            let (i_p, _g5) = img.device_ptr_mut(&stream);
            unsafe {
                memra_mmq_nvfp4_f8f4_v2_gateup_silu(
                    g_p as *const core::ffi::c_void,
                    u_p as *const core::ffi::c_void,
                    a_p as *const core::ffi::c_void,
                    o_p as *mut core::ffi::c_void,
                    in_f as i32,
                    nf as i32,
                    m as i32,
                    i_p as *mut core::ffi::c_void,
                    stream.cu_stream() as *mut core::ffi::c_void,
                    *gs,
                    *us,
                    *grp as i32,
                    self.f8f4_v3_arg(),
                )
            }
        };
        if rc != 0 {
            return Err(format!("F8F4 v2 gate/up silu rc={rc}").into());
        }
        drop(img);
        if let Some((res, dst)) = resid {
            let (r_p, d_p) = (self.addr_f32(res), self.addr_f32_mut(dst));
            self.f8f4_gemm_preq_resid_raw(db, &act_out, m, nf, out_f, *ds, *drp, r_p, d_p)?;
            return Ok(None);
        }
        Ok(Some(self.f8f4_gemm_preq(
            db, &act_out, m, nf, out_f, *ds, *drp, true,
        )?))
    }

    /// kernel-check `MMQ-F8F4-V2-GATEUP`: the fused gate/up silu launch's down-GEMM activation
    /// (bare weights in layout `rp`, macro-scales `scales` = (gate, up)), and the reference: the two
    /// plain v2 GEMMs then the v2 silu quantize.
    #[allow(clippy::too_many_arguments)] // allow: mirrors the FFI launch contract
    pub fn f8f4_gateup_silu_act_arm_raw(
        &self,
        w_gate: &CudaSlice<u8>,
        w_up: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        nf: usize,
        scales: (f32, f32),
        rp: bool,
        fused: bool,
    ) -> Result<CudaSlice<u8>, Box<dyn std::error::Error>> {
        let act = self.f8f4_quantize(x, m, in_f, true)?;
        let out_bytes = unsafe { memra_mmq_nvfp4_f8f4_v2_act_bytes(nf as i32, m as i32) };
        let mut act_out = self.alloc_uninit::<u8>(out_bytes)?;
        if fused {
            let img_bytes =
                unsafe { memra_mmq_nvfp4_f8f4_v2_img_bytes(in_f as i32, (2 * nf) as i32) };
            let mut img = self.alloc_uninit::<u8>(img_bytes)?;
            let rc = {
                let stream = self.gpu.stream();
                let (g_p, _g1) = w_gate.device_ptr(&stream);
                let (u_p, _g2) = w_up.device_ptr(&stream);
                let (a_p, _g3) = act.device_ptr(&stream);
                let (o_p, _g4) = act_out.device_ptr_mut(&stream);
                let (i_p, _g5) = img.device_ptr_mut(&stream);
                unsafe {
                    memra_mmq_nvfp4_f8f4_v2_gateup_silu(
                        g_p as *const core::ffi::c_void,
                        u_p as *const core::ffi::c_void,
                        a_p as *const core::ffi::c_void,
                        o_p as *mut core::ffi::c_void,
                        in_f as i32,
                        nf as i32,
                        m as i32,
                        i_p as *mut core::ffi::c_void,
                        stream.cu_stream() as *mut core::ffi::c_void,
                        scales.0,
                        scales.1,
                        rp as i32,
                        self.f8f4_v3_arg(),
                    )
                }
            };
            if rc != 0 {
                return Err(format!("F8F4 v2 gate/up silu rc={rc}").into());
            }
            return Ok(act_out);
        }
        let g = self.f8f4_gemm_preq(w_gate, &act, m, in_f, nf, scales.0, rp, true)?;
        let u = self.f8f4_gemm_preq(w_up, &act, m, in_f, nf, scales.1, rp, true)?;
        let rq = {
            let stream = self.gpu.stream();
            let (g_p, _g1) = g.device_ptr(&stream);
            let (u_p, _g2) = u.device_ptr(&stream);
            let (o_p, _g3) = act_out.device_ptr_mut(&stream);
            unsafe {
                memra_mmq_nvfp4_f8f4_v2_quantize_act_silu(
                    g_p as *const f32,
                    u_p as *const f32,
                    o_p as *mut core::ffi::c_void,
                    nf as i32,
                    m as i32,
                    nf as i64,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            }
        };
        if rq != 0 {
            return Err(format!("F8F4 v2 silu quantize rc={rq}").into());
        }
        Ok(act_out)
    }

    /// `matmul_prefill(w, silu(gate) * up, m)` for a weight `f8f4_prefill_direct` admits, with
    /// the activation formed inside the F8F4 quantizer: the same e4m3 bytes and scales the
    /// unfused `silu_mul` + quantize produce, without the f32 [m, in_f] activation pass.
    pub fn matmul_prefill_silu_f8f4(
        &self,
        w: &crate::model::GpuTensor,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        m: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        use crate::model::GpuTensor;
        if !self.f8f4_prefill_direct(w, m) {
            return Err("matmul_prefill_silu_f8f4: weight not on the F8F4 prefill route".into());
        }
        let GpuTensor::Quant {
            bytes, scale, rp, ..
        } = w
        else {
            return Err("matmul_prefill_silu_f8f4: not a Quant tensor".into());
        };
        let (in_f, out_f) = (w.in_features(), w.out_features());
        let v2 = self.f8f4_v2_on(in_f, out_f, m);
        self.mmq_nvfp4_f8f4_silu_launch_arm(bytes, gate, up, m, in_f, out_f, *scale, *rp, v2)
    }

    /// Bare fused-silu F8F4 launch (no macro-scale, GGUF layout) for the kernel-check byte cell
    /// against `silu_mul` + `qmatvec_mmq_nvfp4_w4a8_raw` on the F8F4 route.
    pub fn qmatvec_mmq_nvfp4_f8f4_silu_raw(
        &self,
        bytes: &CudaSlice<u8>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let v2 = self.f8f4_v2_on(in_f, out_f, m);
        self.mmq_nvfp4_f8f4_silu_launch_arm(bytes, gate, up, m, in_f, out_f, 1.0, false, v2)
    }

    #[allow(clippy::too_many_arguments)] // allow: mirrors the FFI launch contract
    fn mmq_nvfp4_f8f4_silu_launch_arm(
        &self,
        bytes: &CudaSlice<u8>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        scale: f32,
        rp: bool,
        v2: bool,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let act_bytes = unsafe {
            if v2 {
                memra_mmq_nvfp4_f8f4_v2_act_bytes(in_f as i32, m as i32)
            } else {
                memra_mmq_nvfp4_w4a8_act_bytes(in_f as i32, m as i32)
            }
        };
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        let rq = {
            let stream = self.gpu.stream();
            let (g_p, _gg) = gate.device_ptr(&stream);
            let (u_p, _gu) = up.device_ptr(&stream);
            let (s_p, _gs) = scratch.device_ptr_mut(&stream);
            let st = stream.cu_stream() as *mut core::ffi::c_void;
            unsafe {
                if v2 {
                    memra_mmq_nvfp4_f8f4_v2_quantize_act_silu(
                        g_p as *const f32,
                        u_p as *const f32,
                        s_p as *mut core::ffi::c_void,
                        in_f as i32,
                        m as i32,
                        in_f as i64,
                        st,
                    )
                } else {
                    memra_mmq_nvfp4_f8f4_quantize_act_silu(
                        g_p as *const f32,
                        u_p as *const f32,
                        s_p as *mut core::ffi::c_void,
                        in_f as i32,
                        m as i32,
                        in_f as i64,
                        st,
                    )
                }
            }
        };
        if rq != 0 {
            // 1000+e: the fused quantizer launch (v1 or v2 store).
            return Err(format!("F8F4 silu quantize (v2={v2}) rc={rq}").into());
        }
        self.f8f4_gemm_preq(bytes, &scratch, m, in_f, out_f, scale, rp, v2)
    }

    #[allow(clippy::too_many_arguments)] // allow: the parameter list mirrors the kernel/FFI/call contract; bundling into a struct is a refactor, not a lint fix
    fn qmatvec_mmq_nvfp4_w4a8_scaled(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        scale: f32,
        rp: bool,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        // MEMRA_MMQ_F8F4: the R-B W4A8-FP8 tile (own numeric config; battery-gated seam).
        // SM100 compiles this route with the existing plain-E4M3 rollback form; SM120 keeps the
        // faster block-scale identity form. Both consume the same scratch and numeric program.
        // Default ON only on a unified-memory 120a-family device (GB10), where it measured
        // +15.4% prefill with served acceptance up and the quality panel in band
        // (research/gb10-tuning-20261102); every discrete card keeps W4A8. `0`/`1` decide.
        let f8f4 = self.mmq_f8f4_route();
        assert!(
            in_f.is_multiple_of(64),
            "MMQ NVFP4 W4A8 requires in_f % 64 == 0, got {in_f}"
        );
        let act_bytes = unsafe { memra_mmq_nvfp4_w4a8_act_bytes(in_f as i32, m as i32) };
        // Quantize-once scope (`Engine::matmul_group`): the same unmodified activation already
        // quantized for an earlier weight of the group reuses that e4m3 scratch, the bytes the
        // quantizer would write again; the first weight keeps its scratch for the rest.
        let mut group = self.f8f4_act_group.lock().unwrap();
        let x_key = {
            let stream = self.gpu.stream();
            let (p, _g) = x.device_ptr(&stream);
            p
        };
        let v2 = f8f4 && self.f8f4_v2_on(in_f, out_f, m);
        let in_group = f8f4
            && group
                .as_ref()
                .is_some_and(|g| g.x_ptr == x_key && g.in_f == in_f && g.m == m);
        if v2 {
            // v2 tile: the same activation bytes in the v2 layout, quantized once per group.
            if in_group
                && let Some(prev) = group
                    .as_ref()
                    .filter(|g| g.v2)
                    .and_then(|g| g.scratch.as_ref())
            {
                let y = self.f8f4_gemm_preq(bytes, prev, m, in_f, out_f, scale, rp, true)?;
                if let Some(g) = group.as_mut() {
                    g.seeded_uses += 1;
                }
                return Ok(y);
            }
            if in_group && group.as_ref().is_some_and(|g| !g.x_written) {
                return Err("F8F4 v2: no seeded scratch for an unwritten activation".into());
            }
            let act = self.f8f4_quantize(x, m, in_f, true)?;
            let y = self.f8f4_gemm_preq(bytes, &act, m, in_f, out_f, scale, rp, true)?;
            if in_group && let Some(g) = group.as_mut() {
                g.scratch = Some(act);
                g.v2 = true;
            }
            return Ok(y);
        }
        let mut y = self.alloc_uninit::<f32>(m * out_f)?;
        if in_group
            && let Some(prev) = group
                .as_ref()
                .filter(|g| !g.v2)
                .and_then(|g| g.scratch.as_ref())
        {
            let rc = {
                let stream = self.gpu.stream();
                let (w_p, _gw) = bytes.device_ptr(&stream);
                let (s_p, _gs) = prev.device_ptr(&stream);
                let (y_p, _gy) = y.device_ptr_mut(&stream);
                unsafe {
                    memra_mmq_nvfp4_f8f4_preq(
                        w_p as *const core::ffi::c_void,
                        s_p as *const core::ffi::c_void,
                        y_p as *mut f32,
                        in_f as i32,
                        out_f as i32,
                        m as i32,
                        stream.cu_stream() as *mut core::ffi::c_void,
                        scale,
                        rp as i32,
                    )
                }
            };
            if rc != 0 {
                return Err(format!("memra_mmq_nvfp4_f8f4_preq(group) rc={rc}").into());
            }
            return Ok(y);
        }
        if in_group && group.as_ref().is_some_and(|g| !g.x_written) {
            return Err("F8F4 v1: no seeded scratch for an unwritten activation".into());
        }
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        self.mmq_nvfp4_w4a8_launch(
            bytes,
            x,
            &mut y,
            &mut scratch,
            m,
            in_f,
            out_f,
            scale,
            rp,
            f8f4,
        )?;
        if in_group && let Some(g) = group.as_mut() {
            g.scratch = Some(scratch);
            g.v2 = false;
        }
        Ok(y)
    }

    /// The W4A8 (or, `f8f4`, the F8F4) MMQ launch that quantizes `x` into `scratch` and writes
    /// `y[..m * out_f]`: the one launch both `qmatvec_mmq_nvfp4_w4a8_scaled` (into its own fresh
    /// output) and `matmul_prefill_w4a8_into` (into the caller's buffer) issue.
    #[allow(clippy::too_many_arguments)] // allow: the parameter list mirrors the kernel/FFI/call contract; bundling into a struct is a refactor, not a lint fix
    fn mmq_nvfp4_w4a8_launch(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        scratch: &mut CudaSlice<u8>,
        m: usize,
        in_f: usize,
        out_f: usize,
        scale: f32,
        rp: bool,
        f8f4: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let stream = self.gpu.stream();
        let (w_p, _gw) = bytes.device_ptr(&stream);
        let (x_p, _gx) = x.device_ptr(&stream);
        let (y_p, _gy) = y.device_ptr_mut(&stream);
        let (s_p, _gs) = scratch.device_ptr_mut(&stream);
        // Scratch layouts are footprint-identical, so only the entry point swaps.
        let rc = unsafe {
            if f8f4 {
                memra_mmq_nvfp4_f8f4(
                    w_p as *const core::ffi::c_void,
                    x_p as *const f32,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    m as i32,
                    s_p as *mut core::ffi::c_void,
                    stream.cu_stream() as *mut core::ffi::c_void,
                    scale,
                    rp as i32,
                )
            } else {
                memra_mmq_nvfp4_w4a8(
                    w_p as *const core::ffi::c_void,
                    x_p as *const f32,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    m as i32,
                    s_p as *mut core::ffi::c_void,
                    stream.cu_stream() as *mut core::ffi::c_void,
                    scale,
                    rp as i32,
                )
            }
        };
        if rc != 0 {
            return Err(format!("memra_mmq_nvfp4_w4a8(f8f4={f8f4}) rc={rc}").into());
        }
        Ok(())
    }

    /// Whether `matmul_prefill` (and `matmul`, which it reaches for an unstamped weight) runs
    /// `w` at `m` rows on the plain W4A8 MMQ tile, the one arm `matmul_prefill_w4a8_into` writes
    /// into a caller's buffer. It follows that dispatch's order: no calibrated A4 stamp, no FP8
    /// operand or f16 mirror (`try_fp8_gemm`, `try_fp8_blk_mmq` and `try_f16_gemm` return None),
    /// the GEMM tier (`m >= 16` outside a verify-exact scope), `out_f >= 128`, an NVFP4 weight the
    /// MMQ policy takes on W4A8 (`mmq_supports`, `nvfp4_use_w4a8`), and the F8F4 tile off.
    pub(crate) fn mmq_w4a8_into_route(&self, w: &crate::model::GpuTensor, m: usize) -> bool {
        use crate::model::GpuTensor;
        let GpuTensor::Quant {
            qtype,
            rp,
            fp8: None,
            f16: None,
            a4: None,
            ..
        } = w
        else {
            return false;
        };
        if *qtype != crate::QT_NVFP4
            || m < 16
            || self.verify_exact_on()
            || w.out_features() < 128
            || !self.mmq_supports(w)
            || self.mmq_f8f4_route()
        {
            return false;
        }
        let w4a8_explicit = std::env::var("MEMRA_MMQ_W4A8")
            .map(|v| v != "0")
            .unwrap_or(false);
        nvfp4_use_w4a8(
            *rp,
            w4a8_explicit,
            mmq_w4a8_enabled(),
            std::env::var("MEMRA_MMQ").is_ok(),
        )
    }

    /// `matmul_prefill(w, x, m)` written into `dst[..m * out_f]` instead of a fresh output, when
    /// `mmq_w4a8_into_route` holds: the same launch on the same operands, so the same bytes.
    /// Returns false, writing nothing, for every other arm (the caller then takes the allocating
    /// call). memra#1258: the prime's FFN outputs land in the resident prime slabs, so a prime
    /// call stops drawing two [t, n_ff] and one [t, n_embd] f32 planes per layer from the pool.
    /// Only `HybridModel::prime_layers` calls it (`only_prime_layers_writes_gemm_outputs_into_slabs`).
    pub(crate) fn matmul_prefill_w4a8_into(
        &self,
        w: &crate::model::GpuTensor,
        x: &CudaSlice<f32>,
        m: usize,
        dst: &mut CudaSlice<f32>,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        if !self.mmq_w4a8_into_route(w, m) {
            return Ok(false);
        }
        let crate::model::GpuTensor::Quant {
            bytes, scale, rp, ..
        } = w
        else {
            unreachable!("mmq_w4a8_into_route holds only for a Quant tensor");
        };
        let (in_f, out_f) = (w.in_features(), w.out_features());
        if dst.len() < m * out_f {
            return Err(format!(
                "matmul_prefill_w4a8_into: destination holds {} f32, the output needs {}",
                dst.len(),
                m * out_f
            )
            .into());
        }
        let act_bytes = unsafe { memra_mmq_nvfp4_w4a8_act_bytes(in_f as i32, m as i32) };
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        self.mmq_nvfp4_w4a8_launch(
            bytes,
            x,
            dst,
            &mut scratch,
            m,
            in_f,
            out_f,
            *scale,
            *rp,
            false,
        )?;
        Ok(true)
    }

    /// CALIBRATED A4 PREFILL GEMM. Only reachable through `matmul_prefill`, and only for a weight
    /// the artifact stamped with a calibrated multiplier, so decode and speculative verify cannot
    /// land here at any row count. Scratch is the W4A8 footprint (the quantizer writes the same
    /// block_fp4_mmq slab plus one f32 per padded row).
    #[allow(clippy::too_many_arguments)] // allow: the parameter list mirrors the kernel/FFI/call contract; bundling into a struct is a refactor, not a lint fix
    pub fn qmatvec_mmq_nvfp4_calibrated_prefill(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        weight_scale: f32,
        input_scale: f32,
        slot: u32,
        rp: bool,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        // The kernel refuses these itself (rc 2902); refusing here keeps the caller's fallback
        // decision in Rust instead of turning a shape mismatch into a launch error.
        if !in_f.is_multiple_of(512) || !input_scale.is_finite() || input_scale <= 0.0 {
            return Err(format!(
                "calibrated A4 prefill needs in_f % 512 == 0 and a finite positive scale, got in_f={in_f} scale={input_scale}"
            )
            .into());
        }
        // The CALIBRATED footprint, not the W4A8 one: this quantizer writes a different block
        // layout over GGML_PAD(m, 128) rows. Sizing it with the W4A8 helper wrote megabytes past
        // the end of the allocation on every short prefill.
        let act_bytes =
            unsafe { memra_mmq_nvfp4_calibrated_prefill_act_bytes(in_f as i32, m as i32) };
        if act_bytes == 0 {
            return Err(format!(
                "calibrated A4 prefill: no activation scratch size for in_f={in_f} m={m} \
                 (the kernel is not built into this binary)"
            )
            .into());
        }
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        self.qmatvec_mmq_nvfp4_calibrated_prefill_into(
            bytes,
            x,
            m,
            in_f,
            out_f,
            weight_scale,
            input_scale,
            slot,
            rp,
            &mut scratch,
        )
    }

    /// `qmatvec_mmq_nvfp4_calibrated_prefill` with a CALLER-OWNED scratch, so a gate can poison
    /// the bytes past the declared footprint and prove the quantizer stayed inside it.
    #[allow(clippy::too_many_arguments)] // allow: the parameter list mirrors the kernel/FFI/call contract; bundling into a struct is a refactor, not a lint fix
    pub fn qmatvec_mmq_nvfp4_calibrated_prefill_into(
        &self,
        bytes: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        weight_scale: f32,
        input_scale: f32,
        slot: u32,
        rp: bool,
        scratch: &mut CudaSlice<u8>,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let mut y = self.alloc_uninit::<f32>(m * out_f)?;
        {
            let stream = self.gpu.stream();
            // DIAGNOSTIC ONLY: null while serving, so the quantizer's counter branch is never
            // taken. A diagnostic run points this at this projection's counters.
            let stats = self.a4_clip_stats.lock().unwrap();
            let stats_ptr = match stats.as_ref() {
                Some(buffer) => {
                    let (base, _gc) = buffer.device_ptr(&stream);
                    (base as usize + (slot as usize) * A4_CLIP_STRIDE * std::mem::size_of::<u64>())
                        as *mut core::ffi::c_void
                }
                None => std::ptr::null_mut(),
            };
            let (w_p, _gw) = bytes.device_ptr(&stream);
            let (x_p, _gx) = x.device_ptr(&stream);
            let (y_p, _gy) = y.device_ptr_mut(&stream);
            let (s_p, _gs) = scratch.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_mmq_nvfp4_calibrated_prefill(
                    w_p as *const core::ffi::c_void,
                    x_p as *const f32,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    m as i32,
                    s_p as *mut core::ffi::c_void,
                    stream.cu_stream() as *mut core::ffi::c_void,
                    weight_scale,
                    input_scale,
                    rp as i32,
                    stats_ptr,
                )
            };
            if rc != 0 {
                return Err(format!("memra_mmq_nvfp4_calibrated_prefill rc={rc}").into());
            }
        }
        // Gate-harness capture: the first launch per armed slot at or above the row threshold.
        {
            let mut guard = A4_CAPTURE.lock().unwrap();
            if let Some(state) = guard.as_mut()
                && state.slots.contains(&slot)
                && m >= state.min_rows
                && !state.taken.iter().any(|c| c.slot == slot)
            {
                state.taken.push(A4Capture {
                    slot,
                    m,
                    in_f,
                    out_f,
                    weight_scale,
                    input_scale,
                    rp,
                    x: self.dtoh(x)?,
                    scratch: self.dtoh_u8(scratch)?,
                    y: self.dtoh(&y)?,
                });
            }
        }
        A4_PREFILL_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some(counter) = A4_PREFILL_SLOTS.get(slot as usize) {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(y)
    }

    /// PER-BLOCK FP8 MMQ prefill GEMM (cu/mmq_fp8_blk.cu). `w_e4m3` is the raw checkpoint e4m3
    /// plane [out_f x in_f] and `blk_scales` the device f32 grid [ceil(out_f/128) x
    /// ceil(in_f/128)] — no re-quantization of either.
    pub fn qmatvec_mmq_fp8_blk(
        &self,
        w_e4m3: &CudaSlice<u8>,
        blk_scales: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        self.qmatvec_mmq_fp8_blk_scaled(w_e4m3, blk_scales, x, m, in_f, out_f, 1.0)
    }

    #[allow(clippy::too_many_arguments)] // allow: the parameter list mirrors the kernel/FFI/call contract; bundling into a struct is a refactor, not a lint fix
    pub fn qmatvec_mmq_fp8_blk_scaled(
        &self,
        w_e4m3: &CudaSlice<u8>,
        blk_scales: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
        scale: f32,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        if cfg!(memra_sm100_tcgen05) && std::env::var("MEMRA_FP8_MMQ").as_deref() != Ok("1") {
            return Err(
                "B200 block-FP8 tcgen05 is NativeReference but not tuned; set \
                 MEMRA_FP8_MMQ=1 only for explicit qualification or research (the pinned \
                 pp1483 receipt measured 0.173x the established fallback)"
                    .into(),
            );
        }
        assert!(
            in_f.is_multiple_of(16),
            "per-block FP8 MMQ requires in_f % 16 == 0, got {in_f}"
        );
        #[allow(clippy::manual_div_ceil)]
        // allow: explicit (n + k - 1) / k is the load-bearing sizing form, kept textually identical to the kernel-side math
        let want_scales = ((out_f + 127) / 128) * ((in_f + 127) / 128);
        assert!(
            blk_scales.len() >= want_scales,
            "blk_scales too small: {} < {want_scales}",
            blk_scales.len()
        );
        assert!(
            w_e4m3.len() >= out_f * in_f,
            "e4m3 plane too small: {} < {}",
            w_e4m3.len(),
            out_f * in_f
        );
        let act_bytes = unsafe { memra_mmq_fp8_blk_act_bytes(in_f as i32, m as i32) };
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        let mut y = self.alloc_uninit::<f32>(m * out_f)?;
        {
            let stream = self.gpu.stream();
            let (w_p, _gw) = w_e4m3.device_ptr(&stream);
            let (sc_p, _gsc) = blk_scales.device_ptr(&stream);
            let (x_p, _gx) = x.device_ptr(&stream);
            let (y_p, _gy) = y.device_ptr_mut(&stream);
            let (s_p, _gs) = scratch.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_mmq_fp8_blk(
                    w_p as *const core::ffi::c_void,
                    sc_p as *const f32,
                    x_p as *const f32,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    m as i32,
                    s_p as *mut core::ffi::c_void,
                    stream.cu_stream() as *mut core::ffi::c_void,
                    scale,
                )
            };
            if rc != 0 {
                return Err(format!("memra_mmq_fp8_blk rc={rc}").into());
            }
        }
        Ok(y)
    }

    /// View-backed twin of `qmatvec_mmq_fp8_blk`. Resident expert banks remain in their
    /// layer-wide allocations while the selected expert and token rows are passed as views.
    /// The CUDA launcher still performs dynamic E4M3 activation quantization; no Q8 activation
    /// sidecar is created.
    pub fn qmatvec_mmq_fp8_blk_view(
        &self,
        w_e4m3: &CudaView<'_, u8>,
        blk_scales: &CudaView<'_, f32>,
        x: &CudaView<'_, f32>,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        if cfg!(memra_sm100_tcgen05) && std::env::var("MEMRA_FP8_MMQ").as_deref() != Ok("1") {
            return Err(
                "B200 block-FP8 tcgen05 is NativeReference but not tuned; set \
                 MEMRA_FP8_MMQ=1 only for explicit qualification or research (the pinned \
                 pp1483 receipt measured 0.173x the established fallback)"
                    .into(),
            );
        }
        assert!(
            in_f.is_multiple_of(16),
            "per-block FP8 MMQ requires in_f % 16 == 0, got {in_f}"
        );
        let want_scales = out_f.div_ceil(128) * in_f.div_ceil(128);
        assert!(
            blk_scales.len() >= want_scales,
            "blk_scales view too small: {} < {want_scales}",
            blk_scales.len()
        );
        assert!(
            w_e4m3.len() >= out_f * in_f,
            "e4m3 view too small: {} < {}",
            w_e4m3.len(),
            out_f * in_f
        );
        assert!(
            x.len() >= m * in_f,
            "activation view too small: {} < {}",
            x.len(),
            m * in_f
        );

        let act_bytes = unsafe { memra_mmq_fp8_blk_act_bytes(in_f as i32, m as i32) };
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        let mut y = self.alloc_uninit::<f32>(m * out_f)?;
        {
            let stream = self.gpu.stream();
            let (w_p, _gw) = w_e4m3.device_ptr(&stream);
            let (sc_p, _gsc) = blk_scales.device_ptr(&stream);
            let (x_p, _gx) = x.device_ptr(&stream);
            let (y_p, _gy) = y.device_ptr_mut(&stream);
            let (s_p, _gs) = scratch.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_mmq_fp8_blk(
                    w_p as *const core::ffi::c_void,
                    sc_p as *const f32,
                    x_p as *const f32,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    m as i32,
                    s_p as *mut core::ffi::c_void,
                    stream.cu_stream() as *mut core::ffi::c_void,
                    1.0,
                )
            };
            if rc != 0 {
                return Err(format!("memra_mmq_fp8_blk(view) rc={rc}").into());
            }
        }
        Ok(y)
    }

    /// Count e4m3 NaN codes (magnitude 0x7F) in a device e4m3 plane. 0 is the precondition for
    /// routing that tensor through `qmatvec_mmq_fp8_blk` (hardware decodes them to NaN, the
    /// host/ARM B' reference to 0.0).
    pub fn fp8_blk_nan_count(
        &self,
        w_e4m3: &CudaSlice<u8>,
    ) -> Result<u32, Box<dyn std::error::Error>> {
        let mut cnt = self.htod_u32_v(&[0u32])?;
        let n = w_e4m3.len();
        {
            let stream = self.gpu.stream();
            let (w_p, _gw) = w_e4m3.device_ptr(&stream);
            let (c_p, _gc) = cnt.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_fp8_blk_count_nan(
                    w_p as *const core::ffi::c_void,
                    n,
                    c_p as *mut u32,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_fp8_blk_count_nan rc={rc}").into());
            }
        }
        Ok(self.dtoh_u32(&cnt)?[0])
    }

    /// Quantize token-major f32 activation [n_tokens, in_f] to the block_q8_1_mmq (D4) scratch the
    /// IQ expert-MMA kernel consumes. Returns the scratch buffer (one per proj input per layer).
    pub fn mmq_iq_quantize_act(
        &self,
        x: &CudaSlice<f32>,
        in_f: usize,
        n_tokens: usize,
    ) -> Result<CudaSlice<u8>, Box<dyn std::error::Error>> {
        let act_bytes = unsafe { memra_mmq_iq_experts_act_bytes(in_f as i32, n_tokens as i32) };
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        {
            let stream = self.gpu.stream();
            let (x_p, _gx) = x.device_ptr(&stream);
            let (s_p, _gs) = scratch.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_mmq_iq_quantize_act(
                    x_p as *const f32,
                    s_p as *mut core::ffi::c_void,
                    in_f as i32,
                    n_tokens as i32,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_mmq_iq_quantize_act rc={rc}").into());
            }
        }
        Ok(scratch)
    }

    /// Fused act-epilogue (research lever #3): silu/gelu(gate)*up + D4 quantize in one launch —
    /// replaces moe_pairs_{silu,gelu}_mul + mmq_iq_quantize_act without materializing the f32 act
    /// buffer (saves one full write + one full read pass over [n_pairs x n_ff]). Scratch bytes are
    /// BYTE-IDENTICAL to the two-pass path (kernel-check `iq fused act+quant` gates it).
    /// `act_kind`: 0 = silu*mul (qwen35moe), 1 = gelu_tanh*mul (gemma4).
    pub fn mmq_iq_fused_act_quant(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        in_f: usize,
        n_tokens: usize,
        act_kind: i32,
    ) -> Result<CudaSlice<u8>, Box<dyn std::error::Error>> {
        let act_bytes = unsafe { memra_mmq_iq_experts_act_bytes(in_f as i32, n_tokens as i32) };
        let mut scratch = self.alloc_uninit::<u8>(act_bytes)?;
        {
            let stream = self.gpu.stream();
            let (g_p, _gg) = gate.device_ptr(&stream);
            let (u_p, _gu) = up.device_ptr(&stream);
            let (s_p, _gs) = scratch.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_mmq_iq_fused_act_quant(
                    g_p as *const f32,
                    u_p as *const f32,
                    s_p as *mut core::ffi::c_void,
                    in_f as i32,
                    n_tokens as i32,
                    act_kind,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_mmq_iq_fused_act_quant rc={rc}").into());
            }
        }
        Ok(scratch)
    }

    /// Expert-segmented IQ3_S/IQ4_XS int8-MMA MMQ (the m16n8k16.s8 analog of moe_pairs_matvec_q8_dec).
    /// Same CSR inputs (table/ex_ids/ex_off/ex_pairs/pair_tok) + a pre-quantized q8_1_mmq activation
    /// scratch (from `mmq_iq_quantize_act` over n_tokens). y = [n_pairs, out_f] pair-major.
    #[allow(clippy::too_many_arguments)]
    pub fn mmq_iq_experts(
        &self,
        table: &CudaSlice<u64>,
        proj: i32,
        n_expert: usize,
        ex_ids: &CudaSlice<i32>,
        ex_off: &CudaSlice<i32>,
        ex_pairs: &CudaSlice<i32>,
        pair_tok: &CudaSlice<i32>,
        act_scratch: &CudaSlice<u8>,
        in_f: usize,
        out_f: usize,
        n_active: usize,
        n_pairs: usize,
        n_tokens: usize,
        qtype: i32,
        row_bytes: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let mut y = self.alloc_uninit::<f32>(n_pairs * out_f)?;
        {
            let stream = self.gpu.stream();
            let (tab_p, _g0) = table.device_ptr(&stream);
            let (ei_p, _g1) = ex_ids.device_ptr(&stream);
            let (eo_p, _g2) = ex_off.device_ptr(&stream);
            let (ep_p, _g3) = ex_pairs.device_ptr(&stream);
            let (pt_p, _g4) = pair_tok.device_ptr(&stream);
            let (as_p, _g5) = act_scratch.device_ptr(&stream);
            let (y_p, _g6) = y.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_mmq_iq_experts(
                    tab_p as *const u64,
                    proj,
                    n_expert as i32,
                    ei_p as *const i32,
                    eo_p as *const i32,
                    ep_p as *const i32,
                    pt_p as *const i32,
                    as_p as *const core::ffi::c_void,
                    y_p as *mut f32,
                    in_f as i32,
                    out_f as i32,
                    n_active as i32,
                    n_tokens as i32,
                    qtype,
                    row_bytes as i64,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_mmq_iq_experts rc={rc}").into());
            }
        }
        Ok(y)
    }

    /// Gather+convert the activation to f16 pair-major [n_pairs, in_f] for the grouped
    /// GEMM, normalized per row by its amax (raw f16 overflows on gemma's activation
    /// spikes — round 46 NaN find). Returns (act_f16, row_scales) — the scales fold back
    /// into the GEMM output. `pair_tok` = None when the input is already pair-major.
    pub fn moe_f16g_act(
        &self,
        x: &CudaSlice<f32>,
        pair_tok: Option<&CudaSlice<i32>>,
        in_f: usize,
        n_pairs: usize,
    ) -> Result<(CudaSlice<u8>, CudaSlice<f32>), Box<dyn std::error::Error>> {
        let mut act = self.alloc_uninit::<u8>(n_pairs * in_f * 2)?;
        let mut scales = self.alloc_uninit::<f32>(n_pairs)?;
        {
            let stream = self.gpu.stream();
            let (x_p, _gx) = x.device_ptr(&stream);
            let pt_p = match pair_tok {
                Some(pt) => {
                    let (p, _g) = pt.device_ptr(&stream);
                    p as *const i32
                }
                None => std::ptr::null(),
            };
            let (a_p, _ga) = act.device_ptr_mut(&stream);
            let (s_p, _gs) = scales.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_moe_f16g_gather_act(
                    x_p as *const f32,
                    pt_p,
                    a_p as *mut core::ffi::c_void,
                    s_p as *mut f32,
                    in_f as i32,
                    n_pairs as i32,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_moe_f16g_gather_act rc={rc}").into());
            }
        }
        Ok((act, scales))
    }

    /// Bind the RUNTIME API's current device to `ordinal`. Every raw `<<<>>>` launch in the
    /// grouped-MoE FFI follows this, not cudarc's pushed driver context — mandatory before
    /// calling the FFI on a non-root rank engine (the TP2 grouped prime), a mismatch is
    /// cudaErrorInvalidValue.
    pub fn bind_runtime_device(&self, ordinal: i32) -> Result<(), Box<dyn std::error::Error>> {
        let rc = unsafe { memra_bind_device(ordinal) };
        if rc != 0 {
            return Err(format!("cudaSetDevice({ordinal}) rc={rc}").into());
        }
        Ok(())
    }

    /// One projection through the grouped f16 lane: dequant the active experts' rows to an
    /// f16 workspace, then ONE grouped GEMM over the CSR groups (variable m per expert).
    /// y = f32 [n_pairs, out_f] pair-major — same layout as mmq_iq_experts.
    /// MEMRA_MOE_F16G=1: cublasGemmGroupedBatchedEx (+ h2f pass + per-projection sync — the
    /// grouped API runs on internal streams unordered with ours, round-47 ledger).
    /// MEMRA_MOE_F16G=2: single-kernel grouped GEMM on the engine stream (round 49) — the
    /// row scale folds into the kernel epilogue; no f16 C, no h2f, NO sync (ordered by
    /// construction). f16-MIRROR numeric class either way (argmax/spec gated, not
    /// byte-identity). Errors on unsupported qtype (caller keeps the MMQ arm as fallback).
    #[allow(clippy::too_many_arguments)]
    // allow: the parameter list mirrors the kernel/FFI/call contract; bundling into a struct is a refactor, not a lint fix
    #[allow(clippy::manual_is_multiple_of)] // allow: divisor is runtime-derived; the modulo form keeps a zero divisor loud (a panic), where is_multiple_of would return false silently
    pub fn moe_f16_grouped(
        &self,
        table: &CudaSlice<u64>,
        proj: i32,
        n_expert: usize,
        ex_ids: &CudaSlice<i32>,
        ex_off_host: &[i32],
        ex_off_dev: &CudaSlice<i32>,
        act_f16: &CudaSlice<u8>,
        act_scale: &CudaSlice<f32>,
        in_f: usize,
        out_f: usize,
        n_active: usize,
        n_pairs: usize,
        qtype: i32,
        row_bytes: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let sk = crate::moe_f16g_mode() >= 2 && in_f.is_multiple_of(32);
        // DIRECT-FROM-QUANT lane (lane/kquant-tile-loaders + lane/iq-direct-loaders, default
        // ON — MEMRA_F16G_DIRECT=0 is the rollback seam): Q4_K/Q6_K/IQ4_XS/IQ3_S expert
        // projections skip the dequant-workspace pass entirely; the sk visitor forms dequant
        // B tiles in-register from the superblocks. Bit-identical to the workspace path by
        // construction (kernel-check "f16g-kq-direct") — this is a pure data-movement change,
        // not a numeric-class change. Admission mirrors the C-side guards; the grid-scan
        // rollback arm (MEMRA_F16G_SK=0) keeps the workspace.
        let (shape_sel, cross) = crate::moe_f16g_sk_params();
        if sk
            && shape_sel >= 0
            && crate::moe_f16g_direct_on(qtype)
            && (qtype == crate::QT_Q4_K
                || qtype == crate::QT_Q6_K
                || qtype == crate::QT_IQ4_XS
                || qtype == crate::QT_IQ3_S
                || qtype == crate::QT_NVFP4
                // v2 slot-major banks read through the same direct lane (kq_fetch's v2 branch),
                // which is what keeps the grouped prime off the 1.5 GB/projection dequant
                // workspace it otherwise falls back to.
                || qtype == crate::QT_NVFP4_V2
                || qtype == crate::QT_NVFP4_MODELOPT)
            // NVFP4 walks 64-value blocks (its 16-value window is one UE4M3 sub-block);
            // the kq/IQ classes walk 256-value superblocks. Mirrors the C-side guard.
            && in_f % (if qtype == crate::QT_NVFP4
                || qtype == crate::QT_NVFP4_V2
                || qtype == crate::QT_NVFP4_MODELOPT
            {
                64
            } else {
                256
            }) == 0
            && n_active <= 512
            && n_active > 0
        {
            let max_m = ex_off_host
                .windows(2)
                .map(|w| w[1] - w[0])
                .max()
                .unwrap_or(0);
            let mut y = self.alloc_uninit::<f32>(n_pairs * out_f)?;
            {
                let stream = self.gpu.stream();
                let (tab_p, _g0) = table.device_ptr(&stream);
                let (ei_p, _g1) = ex_ids.device_ptr(&stream);
                let (a_p, _g2) = act_f16.device_ptr(&stream);
                let (s_p, _g3) = act_scale.device_ptr(&stream);
                let (off_p, _g4) = ex_off_dev.device_ptr(&stream);
                let (y_p, _g5) = y.device_ptr_mut(&stream);
                let rc = unsafe {
                    memra_moe_kq_gemm_sk(
                        tab_p as *const u64,
                        proj,
                        n_expert as i32,
                        ei_p as *const i32,
                        a_p as *const core::ffi::c_void,
                        y_p as *mut f32,
                        s_p as *const f32,
                        off_p as *const i32,
                        ex_off_host.as_ptr(),
                        n_active as i32,
                        max_m,
                        in_f as i32,
                        out_f as i32,
                        qtype,
                        cross,
                        crate::moe_f16g_tail_on() as i32,
                        row_bytes as i64,
                        stream.cu_stream() as *mut core::ffi::c_void,
                    )
                };
                if rc != 0 {
                    return Err(format!("memra_moe_kq_gemm_sk rc={rc}").into());
                }
            }
            return Ok(y);
        }
        // one-time cublas grouped init (algo heuristics + module load cost ~10% of a cold
        // g26 prime when paid inside the first projection): a tiny dummy grouped GEMM at
        // first use, synced, so the real prime runs warm. The =2 path never touches cublas.
        if !sk {
            static WARM: std::sync::Once = std::sync::Once::new();
            let mut warm_err = None;
            WARM.call_once(|| {
                let r = (|| -> Result<(), Box<dyn std::error::Error>> {
                    let w = self.alloc_uninit::<u8>(2 * 32 * 64 * 2)?;
                    let a = self.alloc_uninit::<u8>(4 * 64 * 2)?;
                    let mut yw = self.alloc_uninit::<u8>(4 * 32 * 2)?;
                    let off = [0i32, 2, 4];
                    let stream = self.gpu.stream();
                    let (w_p, _a1) = w.device_ptr(&stream);
                    let (a_p, _a2) = a.device_ptr(&stream);
                    let (y_p, _a3) = yw.device_ptr_mut(&stream);
                    let rc = unsafe {
                        memra_moe_f16g_gemm(
                            w_p as *const core::ffi::c_void,
                            a_p as *const core::ffi::c_void,
                            y_p as *mut core::ffi::c_void,
                            off.as_ptr(),
                            2,
                            64,
                            32,
                            stream.cu_stream() as *mut core::ffi::c_void,
                        )
                    };
                    if rc != 0 {
                        return Err(format!("f16g warmup rc={rc}").into());
                    }
                    self.gpu.stream().synchronize()?;
                    Ok(())
                })();
                if let Err(e) = r {
                    warm_err = Some(e.to_string());
                }
            });
            if let Some(we) = warm_err {
                return Err(we.into());
            }
        }
        let w_bytes = n_active * out_f * in_f * 2;
        let mut w_f16 = self.alloc_uninit::<u8>(w_bytes)?;
        let mut y = self.alloc_uninit::<f32>(n_pairs * out_f)?;
        {
            let stream = self.gpu.stream();
            let (tab_p, _g0) = table.device_ptr(&stream);
            let (ei_p, _g1) = ex_ids.device_ptr(&stream);
            let (w_p, _g2) = w_f16.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_moe_f16g_dequant(
                    tab_p as *const u64,
                    proj,
                    n_expert as i32,
                    ei_p as *const i32,
                    w_p as *mut core::ffi::c_void,
                    in_f as i32,
                    out_f as i32,
                    n_active as i32,
                    qtype,
                    row_bytes as i64,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_moe_f16g_dequant rc={rc}").into());
            }
            let (a_p, _g3) = act_f16.device_ptr(&stream);
            let (s_p, _g6) = act_scale.device_ptr(&stream);
            let (y_p, _g5) = y.device_ptr_mut(&stream);
            if sk {
                let max_m = ex_off_host
                    .windows(2)
                    .map(|w| w[1] - w[0])
                    .max()
                    .unwrap_or(0);
                let (off_p, _g7) = ex_off_dev.device_ptr(&stream);
                let (shape_sel, cross) = crate::moe_f16g_sk_params();
                let rc = unsafe {
                    memra_moe_f16g_gemm_sk(
                        w_p as *const core::ffi::c_void,
                        a_p as *const core::ffi::c_void,
                        y_p as *mut f32,
                        s_p as *const f32,
                        off_p as *const i32,
                        ex_off_host.as_ptr(),
                        n_active as i32,
                        max_m,
                        in_f as i32,
                        out_f as i32,
                        shape_sel,
                        cross,
                        crate::moe_f16g_tail_on() as i32,
                        stream.cu_stream() as *mut core::ffi::c_void,
                    )
                };
                if rc != 0 {
                    return Err(format!("memra_moe_f16g_gemm_sk rc={rc}").into());
                }
            } else {
                let mut y16 = self.alloc_uninit::<u8>(n_pairs * out_f * 2)?;
                let (y16_p, _g4) = y16.device_ptr_mut(&stream);
                let rc = unsafe {
                    memra_moe_f16g_gemm(
                        w_p as *const core::ffi::c_void,
                        a_p as *const core::ffi::c_void,
                        y16_p as *mut core::ffi::c_void,
                        ex_off_host.as_ptr(),
                        n_active as i32,
                        in_f as i32,
                        out_f as i32,
                        stream.cu_stream() as *mut core::ffi::c_void,
                    )
                };
                if rc != 0 {
                    return Err(format!("memra_moe_f16g_gemm rc={rc}").into());
                }
                let rc = unsafe {
                    memra_moe_f16g_h2f_scaled(
                        y16_p as *const core::ffi::c_void,
                        y_p as *mut f32,
                        s_p as *const f32,
                        out_f as i32,
                        n_pairs as i32,
                        stream.cu_stream() as *mut core::ffi::c_void,
                    )
                };
                if rc != 0 {
                    return Err(format!("memra_moe_f16g_h2f_scaled rc={rc}").into());
                }
            }
        }
        // MODE 1 ONLY: cublasGemmGroupedBatchedEx issues through internal streams NOT ordered
        // with ours (round 46: NaN race, clean under sync — 205=205 MATCH). Full sync per
        // projection. Mode 2 (single kernel, our stream) is ordered by construction — no sync,
        // that is the point of this arc.
        if !sk {
            self.gpu.stream().synchronize()?;
        }
        if std::env::var("MEMRA_F16G_DEBUG").is_ok() {
            // FULL NaN/Inf scan of w, act (through h2f) and y — localizes the corrupt stage.
            let wn = n_active * out_f * in_f;
            let an = n_pairs * in_f;
            let mut wf = self.alloc_uninit::<f32>(wn)?;
            let mut af = self.alloc_uninit::<f32>(an)?;
            {
                let stream = self.gpu.stream();
                let (w_p, _a) = w_f16.device_ptr(&stream);
                let (a_p, _b) = act_f16.device_ptr(&stream);
                let (wf_p, _c) = wf.device_ptr_mut(&stream);
                let (af_p, _d) = af.device_ptr_mut(&stream);
                unsafe {
                    memra_moe_f16g_h2f(
                        w_p as *const core::ffi::c_void,
                        wf_p as *mut f32,
                        wn,
                        stream.cu_stream() as *mut core::ffi::c_void,
                    );
                    memra_moe_f16g_h2f(
                        a_p as *const core::ffi::c_void,
                        af_p as *mut f32,
                        an,
                        stream.cu_stream() as *mut core::ffi::c_void,
                    );
                }
            }
            let (wh, ah, yh) = (self.dtoh(&wf)?, self.dtoh(&af)?, self.dtoh(&y)?);
            let scan = |v: &[f32]| -> (usize, f32) {
                let bad = v.iter().filter(|x| !x.is_finite()).count();
                let mx = v
                    .iter()
                    .filter(|x| x.is_finite())
                    .fold(0.0f32, |m, x| m.max(x.abs()));
                (bad, mx)
            };
            let (wb, wm) = scan(&wh);
            let (ab, am) = scan(&ah);
            let (yb, ym) = scan(&yh);
            eprintln!(
                "[f16g-debug] proj={proj} w: bad={wb} max={wm:.3e} | act: bad={ab} \
                       max={am:.3e} | y: bad={yb} max={ym:.3e} (na={n_active} np={n_pairs} \
                       in={in_f} out={out_f})"
            );
        }
        Ok(y)
    }

    /// Raw sk grouped-GEMM entry for kernel-check ("f16g-sk" section): explicit shape/cross
    /// instead of the env policy. shape_sel < 0 = the round-49 grid-scan rollback arm; else
    /// the round-51 problem-visitor split at `cross` (1 forces all-128, i32::MAX all-32).
    /// tail: 1 = the deep tail (32x64x64 3-stage, lane/sk-tail-form) on sub-cross groups,
    /// 0 = the round-51 2-stage 32x64x32 tail.
    /// w_f16 = [n_active][out_f][in_f] f16 bytes, act_f16 = [n_pairs][in_f] f16 bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_f16g_gemm_sk_raw(
        &self,
        w_f16: &CudaSlice<u8>,
        act_f16: &CudaSlice<u8>,
        row_scale: &CudaSlice<f32>,
        ex_off_host: &[i32],
        ex_off_dev: &CudaSlice<i32>,
        in_f: usize,
        out_f: usize,
        n_pairs: usize,
        shape_sel: i32,
        cross: i32,
        tail: i32,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let n_active = ex_off_host.len() - 1;
        let max_m = ex_off_host
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0);
        let mut y = self.alloc_uninit::<f32>(n_pairs * out_f)?;
        {
            let stream = self.gpu.stream();
            let (w_p, _g0) = w_f16.device_ptr(&stream);
            let (a_p, _g1) = act_f16.device_ptr(&stream);
            let (s_p, _g2) = row_scale.device_ptr(&stream);
            let (off_p, _g3) = ex_off_dev.device_ptr(&stream);
            let (y_p, _g4) = y.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_moe_f16g_gemm_sk(
                    w_p as *const core::ffi::c_void,
                    a_p as *const core::ffi::c_void,
                    y_p as *mut f32,
                    s_p as *const f32,
                    off_p as *const i32,
                    ex_off_host.as_ptr(),
                    n_active as i32,
                    max_m,
                    in_f as i32,
                    out_f as i32,
                    shape_sel,
                    cross,
                    tail,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_moe_f16g_gemm_sk rc={rc}").into());
            }
        }
        Ok(y)
    }

    /// Raw direct-from-quant sk grouped-GEMM entry for kernel-check ("f16g-kq-direct"):
    /// explicit cross/tail instead of the env policy. `table` = device u64 pointer table
    /// (proj-major, [n_proj][n_expert] — same contract as moe_f16_grouped), `ex_ids` =
    /// active-expert ids (device). Visitor forms only (the C side rejects anything else).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_kq_gemm_sk_raw(
        &self,
        table: &CudaSlice<u64>,
        proj: i32,
        n_expert: usize,
        ex_ids: &CudaSlice<i32>,
        act_f16: &CudaSlice<u8>,
        row_scale: &CudaSlice<f32>,
        ex_off_host: &[i32],
        ex_off_dev: &CudaSlice<i32>,
        in_f: usize,
        out_f: usize,
        n_pairs: usize,
        qtype: i32,
        row_bytes: usize,
        cross: i32,
        tail: i32,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let n_active = ex_off_host.len() - 1;
        let max_m = ex_off_host
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0);
        let mut y = self.alloc_uninit::<f32>(n_pairs * out_f)?;
        {
            let stream = self.gpu.stream();
            let (tab_p, _g0) = table.device_ptr(&stream);
            let (ei_p, _g1) = ex_ids.device_ptr(&stream);
            let (a_p, _g2) = act_f16.device_ptr(&stream);
            let (s_p, _g3) = row_scale.device_ptr(&stream);
            let (off_p, _g4) = ex_off_dev.device_ptr(&stream);
            let (y_p, _g5) = y.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_moe_kq_gemm_sk(
                    tab_p as *const u64,
                    proj,
                    n_expert as i32,
                    ei_p as *const i32,
                    a_p as *const core::ffi::c_void,
                    y_p as *mut f32,
                    s_p as *const f32,
                    off_p as *const i32,
                    ex_off_host.as_ptr(),
                    n_active as i32,
                    max_m,
                    in_f as i32,
                    out_f as i32,
                    qtype,
                    cross,
                    tail,
                    row_bytes as i64,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_moe_kq_gemm_sk rc={rc}").into());
            }
        }
        Ok(y)
    }

    /// Raw dequant-workspace entry for kernel-check: dequant the active experts' rows to a
    /// fresh f16 workspace via the same kernel `moe_f16_grouped` uses (the direct loaders'
    /// bitwise reference).
    #[allow(clippy::too_many_arguments)] // allow: the parameter list mirrors the kernel/FFI/call contract; bundling into a struct is a refactor, not a lint fix
    pub fn moe_f16g_dequant_raw(
        &self,
        table: &CudaSlice<u64>,
        proj: i32,
        n_expert: usize,
        ex_ids: &CudaSlice<i32>,
        in_f: usize,
        out_f: usize,
        n_active: usize,
        qtype: i32,
        row_bytes: usize,
    ) -> Result<CudaSlice<u8>, Box<dyn std::error::Error>> {
        let mut w_f16 = self.alloc_uninit::<u8>(n_active * out_f * in_f * 2)?;
        {
            let stream = self.gpu.stream();
            let (tab_p, _g0) = table.device_ptr(&stream);
            let (ei_p, _g1) = ex_ids.device_ptr(&stream);
            let (w_p, _g2) = w_f16.device_ptr_mut(&stream);
            let rc = unsafe {
                memra_moe_f16g_dequant(
                    tab_p as *const u64,
                    proj,
                    n_expert as i32,
                    ei_p as *const i32,
                    w_p as *mut core::ffi::c_void,
                    in_f as i32,
                    out_f as i32,
                    n_active as i32,
                    qtype,
                    row_bytes as i64,
                    stream.cu_stream() as *mut core::ffi::c_void,
                )
            };
            if rc != 0 {
                return Err(format!("memra_moe_f16g_dequant rc={rc}").into());
            }
        }
        Ok(w_f16)
    }
}

use memra_gguf::model_packs::qwen35::activation::PROGRAM_SLOTS;

/// Count of calibrated-A4 GEMM launches, for the dispatch-completeness gate.
///
/// Hand-threading the prefill phase through the prime paths fails SAFE (a missed call site runs
/// the old W4A8 program) but it fails SILENTLY: the artifact would declare a 400-linear activation
/// program while the engine executed it on fewer. This counter is what makes that loud -- a prime
/// over the covered layers must issue exactly the stamped-projection count, and the red arm is
/// reverting any one call site and watching the number drop.
pub static A4_PREFILL_LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Reset the calibrated-A4 launch counter and return its previous value.
pub fn a4_prefill_launches_reset() -> u64 {
    A4_PREFILL_LAUNCHES.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// One captured A4 GEMM: the REAL activations, the quantizer's emitted scratch and the kernel's
/// output, taken from a live prime. The arithmetic oracle cannot use synthetic inputs -- the whole
/// question is whether the kernel implements the intended program on the activations this model
/// actually produces.
pub struct A4Capture {
    pub slot: u32,
    pub m: usize,
    pub in_f: usize,
    pub out_f: usize,
    pub weight_scale: f32,
    pub input_scale: f32,
    pub rp: bool,
    pub x: Vec<f32>,
    pub scratch: Vec<u8>,
    pub y: Vec<f32>,
}

#[derive(Default)]
pub struct A4CaptureState {
    pub slots: Vec<u32>,
    pub min_rows: usize,
    pub taken: Vec<A4Capture>,
}

static A4_CAPTURE: std::sync::Mutex<Option<A4CaptureState>> = std::sync::Mutex::new(None);

/// Arm the capture for these program slots. Gate-harness only; nothing arms it while serving.
pub fn a4_capture_arm(slots: Vec<u32>, min_rows: usize) {
    *A4_CAPTURE.lock().unwrap() = Some(A4CaptureState {
        slots,
        min_rows,
        taken: Vec::new(),
    });
}

/// Disarm and return whatever the prime captured.
pub fn a4_capture_take() -> Vec<A4Capture> {
    A4_CAPTURE
        .lock()
        .unwrap()
        .take()
        .map(|s| s.taken)
        .unwrap_or_default()
}

/// u64 counters per program slot in the clipping-diagnostic buffer: 0 values seen, 1 values at
/// the E2M1 +/-6 grid end, 2 values above 6*448*global, 3 blocks whose raw UE4M3 scale saturated
/// at 448, 4 blocks seen. 5..8 are padding so one slot's counters do not share a cache line with
/// the next slot's under the atomics.
pub const A4_CLIP_STRIDE: usize = 8;

/// u64 slots per projection in the RECALIBRATION buffer: [0] values seen, [1] amax bits,
/// [2] exact zeros, [8+b] a 64-bin log2 histogram of |x| with bin b covering
/// [2^(b-40), 2^(b-39)). Wide enough to read a percentile or search an MSE-optimal clip.
pub const A4_STATS_STRIDE: usize = 72;

static A4_STATS: std::sync::Mutex<Option<CudaSlice<u64>>> = std::sync::Mutex::new(None);

/// The recalibration buffer, for the Engine methods that arm and drain it.
pub fn a4_stats_buffer() -> &'static std::sync::Mutex<Option<CudaSlice<u64>>> {
    &A4_STATS
}

/// PER-PROJECTION launch counts, indexed by the weight's slot in the activation program.
///
/// The aggregate above can only say a count is wrong. This says WHICH projection is missing,
/// which is the only form of the answer that leads to the unconverted call site.
pub static A4_PREFILL_SLOTS: [std::sync::atomic::AtomicU64; PROGRAM_SLOTS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; PROGRAM_SLOTS];

/// Read every slot counter without zeroing, for a per-call delta.
pub fn a4_prefill_slots_snapshot() -> Vec<u64> {
    A4_PREFILL_SLOTS
        .iter()
        .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
        .collect()
}

/// Snapshot every slot counter and zero them.
pub fn a4_prefill_slots_reset() -> Vec<u64> {
    A4_PREFILL_SLOTS
        .iter()
        .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed))
        .collect()
}

/// Rows from which the v2 F8F4 tile pays for its per-call weight image on GB10
/// (research/gb10-prefill-20261106, gemm-v2 crossover receipts).
pub(crate) const F8F4_V2_MIN_ROWS: usize = 2048;

/// The v2 kernel's shape contract, as `memra_mmq_nvfp4_f8f4_v2_preq` checks it: whole 256-value
/// k groups, an image of `Mp = round_up(out_f, 256)` rows whose pre-pass grid (`Mp / 8` blocks
/// in y) fits the 65,535 limit, and 32-bit mainloop offsets into the image (`Mp * in_f`) and the
/// activation (`m * in_f`).
pub(crate) fn f8f4_v2_kernel_shape_ok(in_f: usize, out_f: usize, m: usize) -> bool {
    let mp = out_f.div_ceil(256) * 256;
    in_f > 0
        && in_f.is_multiple_of(256)
        && out_f > 0
        && mp / 8 <= 65_535
        && (mp as u64) * (in_f as u64) < (1u64 << 32)
        && (m as u64) * (in_f as u64) < (1u64 << 32)
}

/// Where the v2 route applies: the kernel contract plus the image-cost crossover. A weight the
/// contract refuses keeps v1; inside a quantize-once group the scratch records its layout, so a
/// group whose weights split between v1 and v2 re-quantizes instead of reading the wrong one.
fn f8f4_v2_shape_ok(in_f: usize, out_f: usize, m: usize) -> bool {
    f8f4_v2_kernel_shape_ok(in_f, out_f, m) && m >= F8F4_V2_MIN_ROWS
}

/// Whether the prefill MMQ takes the F8F4 route: an explicit `MEMRA_MMQ_F8F4` of `1` or `0`
/// decides; unset, it follows the device (on for a unified-memory 120a-family device, GB10).
fn f8f4_route_on(env: Option<&str>, gb10: bool) -> bool {
    match env {
        Some("1") => true,
        Some("0") => false,
        _ => gb10,
    }
}

#[cfg(test)]
mod f8f4_default_tests {
    #[test]
    fn f8f4_defaults_on_only_on_gb10_and_the_flag_decides_everywhere() {
        use super::f8f4_route_on;
        assert!(f8f4_route_on(None, true), "GB10 takes F8F4 by default");
        assert!(!f8f4_route_on(None, false), "discrete cards keep W4A8");
        assert!(!f8f4_route_on(Some("0"), true), "0 rolls GB10 back to W4A8");
        assert!(f8f4_route_on(Some("1"), false), "1 opts a discrete card in");
        assert!(!f8f4_route_on(Some("yes"), false));
        assert!(f8f4_route_on(Some("yes"), true));
    }

    #[test]
    fn f8f4_v2_applies_from_the_crossover_on_whole_k_groups() {
        use super::{F8F4_V2_MIN_ROWS, f8f4_v2_shape_ok};
        assert!(f8f4_v2_shape_ok(5120, 17408, F8F4_V2_MIN_ROWS));
        assert!(f8f4_v2_shape_ok(17408, 5120, 8192));
        assert!(
            !f8f4_v2_shape_ok(5120, 17408, F8F4_V2_MIN_ROWS - 1),
            "short prompts keep v1"
        );
        assert!(
            !f8f4_v2_shape_ok(5184, 17408, 8192),
            "in_f must be whole 256-value groups"
        );
        assert!(
            !f8f4_v2_shape_ok(17408, 5120, 262144),
            "32-bit activation offsets"
        );
        assert!(
            !f8f4_v2_shape_ok(17408, 248320, 8192),
            "32-bit image offsets: a vocabulary-sized weight at in_f 17408 keeps v1"
        );
        assert!(
            f8f4_v2_shape_ok(5120, 248320, 8192),
            "a 5120-wide vocabulary weight fits"
        );
        assert!(
            !f8f4_v2_shape_ok(4096, 600_000, 8192),
            "the pre-pass grid allows 524,280 image rows"
        );
    }
}
