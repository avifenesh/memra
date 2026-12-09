//! Inkling 2 text on one GPU: the native route of the typed plan
//! (`memra_gguf::model_plan::inkling2`) over the checkpoint's own safetensors, with the
//! weights resident in the bytes the checkpoint stores, a carried cache per slot and the kernels
//! of `cu/inkling2_gpu.cu` (and `cu/inkling2_actq.cu` for the declared expert program).
//!
//! Each plan visit gets a cache slot. Straight plans visit each weight set once. A KV
//! cache per full-attention slot, a KV ring per sliding slot, the last `kernel - 1` inputs of
//! four short convolutions per slot. Nothing here keys on an architecture name: every choice
//! reads the plan (layer class, window, extent, log scale, loop slots, the per-layer expert mode).
//!
//! Numeric classes, per physical layer, from `Inkling2Numerics::experts[layer].activation`:
//!
//! - `Declared` (the family's default): the checkpoint's required activation quantizer, NVFP4
//!   W4A4 or MXFP8 W8A8, on the block-scaled tensor-core GEMMs of `cu/inkling2_actq.cu`.
//! - `Float` (BRING-UP, never the default and never a support claim): the stored expert bytes
//!   on f32 inputs, exact dequantization. It exists because it has an independent oracle.
//!
//! Outside the experts the activations are f32 on the device in both classes; the BF16 rounding
//! points of a serving class are a later, measured decision.
//!
//! A call is a chunk of rows (a prefill chunk or one decode token). Every kernel computes a row
//! from that row alone, so the bits of a row do not depend on the chunking.

use core::ffi::c_void;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaGraph, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, sys};
use memra_gguf::model_plan::{
    ActivationPlan, AttentionInputs, AttentionPlan, BeyondExtent, ClipScale, ExpertActivationMode,
    ExpertWeightFormat, Inkling2Plan, LayerPlan, LogitsTransform, LoopMessageTarget, MlpPlan,
    ModelPlan, MoeMlpPlan, NormKind, NormPlan, RelativeBiasAttentionPlan, ResidualTopology,
    RouterPlan, ShortConvTaps, WeightTransform,
};
use memra_gguf::model_plan::{BlockAttentionPlan, ValueNorm};
use memra_gguf::safetensors::StModel;
use memra_kv::{KvPlane, on_demand_pays, vmm_granularity_for};
use memra_reference::inkling2::ops::decimal;

/// The class a route runs, as the plan names it.
pub fn numeric_class(plan: &ModelPlan) -> Result<String, String> {
    let program = plan.inkling2.as_ref().ok_or("not an inkling2 plan")?;
    Ok(format!(
        "inkling2-gpu-f32-stream/{:?}",
        program.numerics.class
    ))
}

mod bf16_blocks;
mod decode_slots;
mod decode_transitions;
mod decode_visits;
pub use decode_visits::VisitScoring;
mod exl3;
mod expert_product_groups;
mod expert_waves;
mod host_chunk_plan;
mod host_experts;
#[cfg(all(
    feature = "inkling-host-experts",
    target_os = "linux",
    target_arch = "x86_64"
))]
mod host_pair_batches;
mod host_router;
pub use host_router::HostRouterCounters;
#[cfg(feature = "inkling-host-experts")]
mod host_worker;
mod prefill_host_budget;
mod rank_storage;
pub use host_experts::Exl3HostPriorities;
pub use prefill_host_budget::HostVisitProfile;
mod staged_prefill;
use exl3::{DenseBf16, LayerExperts, Matrix, Source};

mod packed_kv;
mod projection_workspace;
mod quartet_stage;
mod window_ring;
use projection_workspace::ProjectionLayout;
#[cfg(feature = "inkling-host-experts")]
mod pinned_sources;
mod ragged_attention;

/// Release model shard pages touched through the mapping (cold experts read during a request).
pub fn release_model_file_pages() -> usize {
    #[cfg(feature = "inkling-host-experts")]
    return pinned_sources::release_file_pages();
    #[cfg(not(feature = "inkling-host-experts"))]
    0
}
#[cfg(feature = "inkling-host-experts")]
mod registered_wave;
mod small_bf16;
mod wave_copy;
#[cfg(feature = "inkling-host-experts")]
mod wave_gather;
mod wave_packet;
mod wave_transfer;
use packed_kv::KvLayout;
pub use small_bf16::SmallBf16Plan;

mod ffi {
    use core::ffi::c_void;
    unsafe extern "C" {
        pub fn memra_ink2g_f16_matrix(
            x: *const f32,
            weight: *const u16,
            y: *mut f32,
            rows: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_tile_words() -> i32;
        pub fn memra_ink2g_gemm(
            x: *const c_void,
            ldx: i64,
            w: *const c_void,
            scales: *const c_void,
            wstride: i64,
            sstride: i64,
            amax: *const f32,
            denom: f32,
            fmt: i32,
            round_bf16: i32,
            tiles: *const u32,
            ntiles: i32,
            xdiv: i32,
            single: i32,
            y: *mut c_void,
            ldy: i64,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_embed(
            table: *const c_void,
            ids: *const u32,
            norm_w: *const f32,
            eps: f64,
            out: *mut f32,
            r: i32,
            h: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_bf16_block_embed(
            table: *const c_void,
            blocks: *const c_void,
            ids: *const u32,
            norm_w: *const f32,
            eps: f64,
            out: *mut f32,
            rows: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_bf16_block_matrix(
            x: *const f32,
            weights: *const c_void,
            blocks: *const c_void,
            y: *mut f32,
            rows: i32,
            outputs: i32,
            inputs: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_bf16_block_jobs(
            xs: *const *const f32,
            ws: *const *const c_void,
            blocks: *const *const c_void,
            ys: *const *mut f32,
            ns: *const i32,
            count: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_grouped_bf16_jobs(
            xs: *const *const f32,
            ws: *const *const c_void,
            blocks: *const *const c_void,
            ys: *const *mut f32,
            ns: *const i32,
            count: i32,
            rows: i32,
            k: i32,
            shared_rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_bf16_shared_rows_layout(
            x: *const f32,
            weights: *const c_void,
            table: *const c_void,
            y: *mut f32,
            rows: i32,
            outputs: i32,
            inputs: i32,
            layout: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_norm(
            x: *const f32,
            norm_w: *const f32,
            eps: f64,
            y: *mut f32,
            r: i32,
            h: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_gemm_tile_v0(
            x: *const c_void,
            ldx: i64,
            w: *const c_void,
            y: *mut c_void,
            ldy: i64,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_gemv_jobs(
            xs: *const *const f32,
            ws: *const *const c_void,
            ys: *const *mut f32,
            ns: *const i32,
            count: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_mix(
            states: *const *const f32,
            ns: i32,
            queries: *const f32,
            nq: i32,
            eps: f64,
            out: *mut f32,
            out_stride: i64,
            r: i32,
            h: i32,
            scratch: *mut f64,
            scratch_len: i64,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_mix_v0(
            states: *const *const f32,
            ns: i32,
            queries: *const f32,
            nq: i32,
            eps: f64,
            out: *mut f32,
            out_stride: i64,
            r: i32,
            h: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_controller(
            x: *const f32,
            msg: *const f32,
            down: *const c_void,
            forget: *const c_void,
            gain: *const c_void,
            eps: f64,
            out: *mut f32,
            r: i32,
            h: i32,
            rank: i32,
            scratch: *mut f64,
            scratch_len: i64,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_controller_v0(
            x: *const f32,
            msg: *const f32,
            down: *const c_void,
            forget: *const c_void,
            gain: *const c_void,
            eps: f64,
            out: *mut f32,
            r: i32,
            h: i32,
            rank: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_heads(
            mode: i32,
            x: *const f32,
            scale: *const f32,
            thr: f64,
            eps: f64,
            posd: *const i64,
            pos0: i64,
            log_floor: i32,
            alpha: f64,
            dst: *mut f32,
            cap: i64,
            r: i32,
            heads: i32,
            width: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_conv(
            mode: i32,
            x: *const f32,
            state_in: *const f32,
            state_out: *mut f32,
            taps: *const f32,
            dynamic: *const f32,
            groups: i32,
            add: *const f32,
            out: *mut f32,
            r: i32,
            c: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_conv_tiled(
            mode: i32,
            x: *const f32,
            state_in: *const f32,
            state_out: *mut f32,
            taps: *const f32,
            dynamic: *const f32,
            groups: i32,
            add: *const f32,
            out: *mut f32,
            r: i32,
            c: i32,
            k: i32,
            prefix: *mut f32,
            row_tile: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_pack_kv_planes(
            key: *const f32,
            value: *const f32,
            keys: *mut u8,
            values: *mut u8,
            ring: i64,
            pos0: i64,
            posd: *const i64,
            rows: i32,
            width: i32,
            key_bits: i32,
            value_bits: i32,
            stream: *mut c_void,
        ) -> i32;
        pub(super) fn memra_ink2g_joint_q8(
            slots: *const super::ragged_attention::SessionView,
            rows: i32,
            q: *const f32,
            rel: *const f32,
            table: *const f32,
            sink: *const f32,
            masked: i32,
            scores: *mut f64,
            words: usize,
            out: *mut f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_attn_kv_planes_scheduled(
            q: *const f32,
            rel: *const f32,
            table: *const f32,
            sink: *const f32,
            keys: *const u8,
            values: *const u8,
            cap: i64,
            posd: *const i64,
            pos0: i64,
            window: i32,
            extent: i32,
            mask_beyond: i32,
            out: *mut f32,
            rows: i32,
            heads: i32,
            kv_heads: i32,
            dim: i32,
            rank: i32,
            scratch: *mut f64,
            scratch_words: usize,
            key_bits: i32,
            value_bits: i32,
            value_chunk: i32,
            online_q8: i32,
            integer_scores: i32,
            split_value_signs: i32,
            compact_heads: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_attn_planned(
            q: *const f32,
            rel: *const f32,
            table: *const f32,
            sink: *const f32,
            kc: *const f32,
            vc: *const f32,
            cap: i64,
            posd: *const i64,
            pos0: i64,
            window: i32,
            extent: i32,
            mask_beyond: i32,
            out: *mut f32,
            r: i32,
            heads: i32,
            kv_heads: i32,
            dim: i32,
            rank: i32,
            scr: *mut f64,
            scr_ld: i64,
            cache_short_prefill: i32,
            value_chunk: i32,
            scratch_words: usize,
            stripe_prefill: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_gate(y: *mut f32, g: *const f32, n: i64, stream: *mut c_void) -> i32;
        pub fn memra_ink2g_route_ex(
            logits: *const f32,
            bias: *const f32,
            scale: f64,
            top_k: i32,
            tie_high: i32,
            ids: *mut u32,
            wts: *mut f32,
            margin: *mut f32,
            r: i32,
            e: i32,
            shortlist: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_swiglu(
            gu: *const f32,
            wts: *const f32,
            gate_cap: f64,
            up_cap: f64,
            act: *mut f32,
            p: i32,
            f: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_swiglu_mapped(
            gu: *const f32,
            wts: *const f32,
            gate_cap: f64,
            up_cap: f64,
            act: *mut f32,
            pairs: i32,
            width: i32,
            stream: *mut c_void,
            pair_map: *const u32,
        ) -> i32;
        pub fn memra_ink2g_sum(
            dn: *const f32,
            wts: *const f32,
            out: *mut f32,
            r: i32,
            top_k: i32,
            h: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_sum_indexed(
            dn: *const f32,
            wts: *const f32,
            out: *mut f32,
            records: *const u32,
            rows: i32,
            top: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_sum_bf16(
            dn: *const c_void,
            wts: *const f32,
            out: *mut f32,
            r: i32,
            top_k: i32,
            h: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_to_bf16(
            x: *const f32,
            y: *mut c_void,
            rows: i32,
            h: i32,
            rep: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_head(
            logits: *mut f32,
            cap: f64,
            best: *mut u32,
            r: i32,
            n: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_tiles(
            ids: *const u32,
            tiles: *mut u32,
            pairs: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_groups(
            ids: *const u32,
            groups: *mut u32,
            pairs: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2g_copy(
            dst: *mut c_void,
            src: *const c_void,
            bytes: i64,
            stream: *mut c_void,
        ) -> i32;

        // cu/inkling2_actq.cu (the declared expert program)
        pub fn memra_ink2_actq_built() -> i32;
        pub fn memra_ink2_actq(
            kind: i32,
            situ: i32,
            x: *const c_void,
            gamma: *const f32,
            rows: *const u32,
            nrows: i32,
            values: *mut c_void,
            scales: *mut c_void,
            amax: *mut f32,
            y: *mut c_void,
            k: i32,
            tg: *const f64,
            tu: *const f64,
            stream: *mut c_void,
        ) -> i32;
        pub fn memra_ink2_expert_gemm_x(
            kind: i32,
            nb: i32,
            act: *const c_void,
            act_scales: *const c_void,
            act_amax: *const f32,
            w: *const c_void,
            w_scales: *const c_void,
            w_amax: *const f32,
            denominator: f32,
            groups: *const u32,
            ngroups: i32,
            xdiv: i32,
            out: *mut c_void,
            acc: *mut f32,
            n: i32,
            k: i32,
            wpb: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

const FMT_BF16: i32 = 0;
const FMT_NVFP4: i32 = 1;
const FMT_MXFP8: i32 = 2;
/// Words of one act-quant group record at `nb = 1` (`memra_ink2_group_words(1)`).
const GROUP_WORDS: usize = 10;

/// Independent BF16 projections of the same input width onto disjoint output planes.
fn bf16_jobs(
    dev: &Dev,
    jobs: &[(u64, u64, u64, usize)],
    rows: usize,
    k: usize,
    blocks: &[u64],
    shared_rows: bool,
) -> Result<(), String> {
    if jobs.len() != blocks.len() && !blocks.is_empty() {
        return Err("BF16 job and block-table counts differ".into());
    }
    let xs: Vec<*const f32> = jobs.iter().map(|j| j.0 as *const f32).collect();
    let ws: Vec<*const c_void> = jobs.iter().map(|j| j.1 as *const c_void).collect();
    let ys: Vec<*mut f32> = jobs.iter().map(|j| j.2 as *mut f32).collect();
    let ns: Vec<i32> = jobs.iter().map(|j| j.3 as i32).collect();
    let status = if rows > 1 || blocks.iter().any(|&address| address != 0) {
        let tables: Vec<_> = blocks
            .iter()
            .map(|&address| address as *const c_void)
            .collect();
        if rows > 1 {
            let label = if shared_rows {
                "memra_ink2g_grouped_bf16_shared_rows"
            } else {
                "memra_ink2g_grouped_bf16_tiles"
            };
            dev.launched(label, unsafe {
                ffi::memra_ink2g_grouped_bf16_jobs(
                    xs.as_ptr(),
                    ws.as_ptr(),
                    tables.as_ptr(),
                    ys.as_ptr(),
                    ns.as_ptr(),
                    ns.len() as i32,
                    rows as i32,
                    k as i32,
                    i32::from(shared_rows),
                    dev.sp(),
                )
            })?;
            dev.small_bf16_projections
                .set(dev.small_bf16_projections.get() + jobs.len() as u64);
            dev.grouped_bf16_launches
                .set(dev.grouped_bf16_launches.get() + 1);
            return Ok(());
        }
        unsafe {
            ffi::memra_ink2g_bf16_block_jobs(
                xs.as_ptr(),
                ws.as_ptr(),
                tables.as_ptr(),
                ys.as_ptr(),
                ns.as_ptr(),
                ns.len() as i32,
                k as i32,
                dev.sp(),
            )
        }
    } else {
        unsafe {
            ffi::memra_ink2g_gemv_jobs(
                xs.as_ptr(),
                ws.as_ptr(),
                ys.as_ptr(),
                ns.as_ptr(),
                ns.len() as i32,
                k as i32,
                dev.sp(),
            )
        }
    };
    // The grouped vector kernel only accepts aligned, bounded widths. The single-row
    // GEMM has the identical reduction order and covers every other supported shape.
    if status == 45042 {
        for (i, &(x, w, y, n)) in jobs.iter().enumerate() {
            if let Some(&table) = blocks.get(i).filter(|&&v| v != 0) {
                dev.launched("memra_ink2g_bf16_block_matrix", unsafe {
                    ffi::memra_ink2g_bf16_block_matrix(
                        x as *const f32,
                        w as *const c_void,
                        table as *const c_void,
                        y as *mut f32,
                        1,
                        n as i32,
                        k as i32,
                        dev.sp(),
                    )
                })?;
                continue;
            }
            dev.launched("memra_ink2g_gemm", unsafe {
                ffi::memra_ink2g_gemm(
                    x as *const c_void,
                    k as i64,
                    w as *const c_void,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    1.0,
                    FMT_BF16,
                    0,
                    std::ptr::null(),
                    0,
                    1,
                    1,
                    y as *mut c_void,
                    n as i64,
                    1,
                    n as i32,
                    k as i32,
                    dev.sp(),
                )
            })?;
        }
        return Ok(());
    }
    dev.launched("memra_ink2g_gemv_jobs", status)
}

fn ck(name: &str, rc: i32) -> Result<(), String> {
    match rc {
        0 => Ok(()),
        45000..=45999 => Err(format!("{name}: contract refused ({rc})")),
        r if r >= 10000 => Err(format!("{name}: CUDA error {}", r - 10000)),
        r => Err(format!("{name}: contract refused ({r})")),
    }
}

/// Wrong programs the checkpoint gate must tell apart from the right one (fault injection of the
/// gate, not runtime options).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RedArms {
    /// Every quantized expert weight multiplies as bf16(its dequantized value), as a BF16 loader
    /// holds it (float class only).
    pub dequant_bf16: bool,
    /// The short convolutions forget their history between calls.
    pub conv_state_dropped: bool,
    /// The router keeps the higher expert among equal keys.
    pub ties_high: bool,
    /// A forward that fails part way commits the conv histories it wrote (the program before the
    /// route's commit rule). Needs `Route::fail_after_slot`.
    pub commit_on_error: bool,
}

/// EXL3 execution settings shared by device projections, expert storage and route construction.
#[derive(Clone, Copy)]
pub struct Exl3ServingOptions {
    pub warp_layout: bool,
    pub contiguous_uploads: bool,
    pub segmented_uploads: bool,
    pub reuse_staged_prefill: bool,
    pub resident_routing: bool,
    pub attention_tile_cache: bool,
    pub attention_value_chunk: usize,
    pub online_q8_attention: bool,
    pub integer_q8_scores: bool,
    pub split_value_signs: bool,
    pub host_expert_ranks: usize,
    pub host_single_decode_ranks: Option<usize>,
    pub single_decode_gpu_miss_floor: usize,
    pub host_cold_only: bool,
    pub host_retained_routing: bool,
    pub host_batch_width: usize,
    pub host_cache_plan: bool,
    pub host_gpu_expert_waves: bool,
    pub host_decode_overlap: bool,
    pub host_upload_overlap: bool,
    pub host_paired_columns: bool,
    pub on_demand_full_kv: bool,
    pub compact_window_kv: bool,
    pub packed_window_tile: usize,
    pub expert_pair_tile: usize,
    pub share_expert_mix_tail: bool,
    pub compact_rank_storage: bool,
    pub router_shortlist: bool,
    pub striped_prefill: bool,
    pub packed_score_rows: usize,
    pub compact_score_heads: bool,
}

impl Exl3ServingOptions {
    fn window_write_chunk(&self, format: KvLayout, chunk: usize) -> usize {
        if self.compact_window_kv && format.packed_bits().is_some() && self.packed_window_tile != 0
        {
            self.packed_window_tile.min(chunk)
        } else {
            chunk
        }
    }

    fn decode_host_ranks(&self, rows: usize) -> usize {
        if rows == 1 {
            self.host_single_decode_ranks
                .unwrap_or(self.host_expert_ranks)
        } else {
            self.host_expert_ranks
        }
    }

    pub fn max_host_ranks(&self) -> usize {
        self.host_expert_ranks.max(self.decode_host_ranks(1))
    }

    pub fn from_environment(packaged_model: bool) -> Self {
        let enabled = |key| std::env::var_os(key).map_or(packaged_model, |value| value == "1");
        Self {
            compact_rank_storage: std::env::var_os("MEMRA_INKLING_EXL3_COMPACT_RANK_STORAGE")
                .is_some_and(|v| v == "1"),
            compact_window_kv: std::env::var_os("MEMRA_INKLING_COMPACT_WINDOW_KV")
                .is_some_and(|v| v == "1"),
            packed_window_tile: std::env::var("MEMRA_INKLING_PACKED_WINDOW_TILE")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
            warp_layout: enabled("MEMRA_INKLING_EXL3_WARP_LAYOUT"),
            contiguous_uploads: enabled("MEMRA_INKLING_EXL3_CONTIGUOUS_UPLOADS"),
            segmented_uploads: std::env::var_os("MEMRA_INKLING_EXL3_SEGMENTED_UPLOADS")
                .is_some_and(|v| v == "1"),
            reuse_staged_prefill: std::env::var_os("MEMRA_INKLING_EXL3_REUSE_STAGED_PREFILL")
                .is_some_and(|v| v == "1"),
            resident_routing: enabled("MEMRA_INKLING_EXL3_RESIDENT_ROUTING"),
            attention_tile_cache: enabled("MEMRA_INKLING_ATTENTION_TILE_CACHE"),
            striped_prefill: std::env::var_os("MEMRA_INKLING_PREFILL_STRIPES")
                .is_some_and(|v| v == "16"),
            compact_score_heads: std::env::var_os("MEMRA_INKLING_COMPACT_SCORE_HEADS")
                .is_some_and(|v| v == "1"),
            packed_score_rows: std::env::var("MEMRA_INKLING_PACKED_SCORE_ROWS")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|rows| (1..=16).contains(rows))
                .unwrap_or(1),
            router_shortlist: std::env::var_os("MEMRA_INKLING_ROUTER_TOPK")
                .is_some_and(|v| v == "1"),
            share_expert_mix_tail: std::env::var_os("MEMRA_INKLING_EXL3_SHARE_EXPERT_MIX_TAIL")
                .is_some_and(|v| v == "1"),
            expert_pair_tile: std::env::var("MEMRA_INKLING_EXL3_EXPERT_PAIR_TILE")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|&value| (1..=65535).contains(&value))
                .unwrap_or(0),
            host_expert_ranks: std::env::var("MEMRA_INKLING_EXL3_HOST_RANKS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|n| (1..=8).contains(n))
                .unwrap_or(0),
            host_single_decode_ranks: std::env::var("MEMRA_INKLING_EXL3_HOST_SINGLE_DECODE_RANKS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n <= 8),
            single_decode_gpu_miss_floor: std::env::var(
                "MEMRA_INKLING_EXL3_SINGLE_DECODE_GPU_MISS_FLOOR",
            )
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n <= 8)
            .unwrap_or(0),
            host_cold_only: std::env::var_os("MEMRA_INKLING_EXL3_HOST_COLD_ONLY")
                .is_some_and(|v| v == "1"),
            host_retained_routing: std::env::var_os("MEMRA_INKLING_EXL3_HOST_RETAINED_ROUTING")
                .is_some_and(|v| v == "1"),
            host_batch_width: std::env::var("MEMRA_INKLING_EXL3_HOST_BATCH_WIDTH")
                .ok()
                .and_then(|value| value.parse().ok())
                .filter(|width| matches!(width, 1 | 2 | 4))
                .unwrap_or(0),
            host_cache_plan: std::env::var_os("MEMRA_INKLING_EXL3_HOST_CACHE_PLAN")
                .is_some_and(|value| value == "1"),
            host_gpu_expert_waves: std::env::var_os("MEMRA_INKLING_EXL3_HOST_GPU_WAVES")
                .is_some_and(|value| value == "1"),
            host_paired_columns: std::env::var_os("MEMRA_INKLING_EXL3_HOST_PAIRED_COLUMNS")
                .is_some_and(|value| value == "1"),
            host_decode_overlap: std::env::var_os("MEMRA_INKLING_EXL3_HOST_DECODE_OVERLAP")
                .is_some_and(|value| value == "1"),
            host_upload_overlap: std::env::var_os("MEMRA_INKLING_EXL3_HOST_UPLOAD_OVERLAP")
                .is_some_and(|value| value == "1"),
            split_value_signs: std::env::var_os("MEMRA_INKLING_SPLIT_VALUE_SIGNS").as_deref()
                == Some("1".as_ref()),
            integer_q8_scores: std::env::var_os("MEMRA_INKLING_INTEGER_Q8_SCORES")
                .is_some_and(|v| v == "1"),
            online_q8_attention: std::env::var_os("MEMRA_INKLING_ONLINE_Q8_ATTENTION")
                .is_some_and(|v| v == "1"),
            on_demand_full_kv: std::env::var_os("MEMRA_INKLING_ON_DEMAND_FULL_KV")
                .is_some_and(|v| v == "1"),
            attention_value_chunk: match std::env::var("MEMRA_INKLING_ATTENTION_VALUE_CHUNK")
                .as_deref()
            {
                Ok("64") => 64,
                Ok("128") => 128,
                Ok("512") => 512,
                Ok("1024") => 1024,
                _ => 0,
            },
        }
    }
}

/// FP64 score rows, followed (when requested) by per-head denominators and an aligned
/// pair of numerator/absolute-mass sums for each value channel and key segment.
fn attention_workspace_words(
    heads: usize,
    keys: usize,
    max_query_width: usize,
    chunk: usize,
    score_rows: usize,
) -> Result<usize, String> {
    let scores = heads
        .checked_mul(keys)
        .ok_or("attention score workspace overflow")?;
    let prefill = scores
        .checked_mul(score_rows)
        .ok_or("prefill score workspace overflow")?;
    match chunk {
        0 => Ok(prefill),
        64 | 128 | 512 | 1024 => {
            let end = scores
                .checked_add(heads)
                .and_then(|v| v.checked_add(v & 1))
                .ok_or("attention denominator workspace overflow")?;
            keys.div_ceil(chunk)
                .checked_mul(max_query_width)
                .and_then(|v| v.checked_mul(2))
                .and_then(|v| v.checked_add(end))
                .map(|words| words.max(prefill))
                .ok_or_else(|| "attention segment workspace overflow".into())
        }
        _ => Err("unsupported attention value chunk".into()),
    }
}

/// The score rows and value segments have already been allocated when the driver is sampled.
/// Compare alternative context capacities against the budget for both workspace and full KV.
#[allow(clippy::too_many_arguments)]
fn maximum_attention_context(
    budget: usize,
    full_kv_per_position: usize,
    max_window: usize,
    heads: usize,
    max_query_width: usize,
    chunk: usize,
    score_rows: usize,
    score_credit_bytes: usize,
) -> usize {
    if full_kv_per_position == 0 {
        return i64::MAX as usize; // sliding-only routes have no context-dependent allocation
    }
    let mut low = 0;
    let mut high = (budget / full_kv_per_position).min(i64::MAX as usize);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        let fits = attention_workspace_words(
            heads,
            max_window.max(mid),
            max_query_width,
            chunk,
            score_rows,
        )
        .ok()
        .and_then(|words| words.checked_mul(size_of::<f64>()))
        .and_then(|bytes| budget.checked_sub(bytes.saturating_sub(score_credit_bytes)))
        .is_some_and(|free| mid * full_kv_per_position <= free);
        if fits {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    low
}

/// Byte estimates and actual transfers for the optional host rank planner.
#[derive(Clone, Copy, Default)]
pub struct HostPlanCounters {
    pub calls: u64,
    pub changed: u64,
    pub elapsed_ns: u64,
    pub baseline_gpu: u64,
    pub selected_gpu: u64,
    pub observed_gpu: u64,
    pub baseline_host: u64,
    pub selected_host: u64,
}

/// Wall-clock intersections between the CPU kernel and the caller's GPU submission work.
#[derive(Clone, Copy, Default)]
pub struct HostOverlapCounters {
    pub calls: u64,
    pub before_join_ns: u64,
    pub join_wait_ns: u64,
    /// Indexed by actual weight-cache misses for this single row, capped at three.
    pub by_misses: [HostOverlapBucket; 4],
}

#[derive(Clone, Copy, Default)]
pub struct HostOverlapBucket {
    pub calls: u64,
    pub compute_ns: u64,
    pub before_join_ns: u64,
    pub join_wait_ns: u64,
}

#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "inkling-host-experts"), allow(dead_code))]
struct HostPrefillOverlap {
    output_bytes: std::num::NonZeroU64,
    single_call_limit: Option<usize>,
}

/// The device, its stream and what the route did on it.
pub struct Dev {
    st: Arc<CudaStream>,
    /// Kernel launches since the last reset.
    pub launches: Cell<u64>,
    small_bf16_plan: SmallBf16Plan,
    host_router_threads: usize,
    host_router: host_router::Runtime,
    pub host_router_counters: Cell<HostRouterCounters>,
    joint_q8_attention: bool,
    pub joint_q8_layers: Cell<u64>,
    pub small_bf16_projections: Cell<u64>,
    pub grouped_bf16_launches: Cell<u64>,
    pub window_backup_bytes: Cell<u64>,
    /// Device-to-device copies since the last reset.
    pub copies: Cell<u64>,
    /// Host round trips (a download the route itself needs) since the last reset.
    pub round_trips: Cell<u64>,
    pub host_expert_pairs: Cell<u64>,
    pub host_expert_waves: Cell<u64>,
    pub host_expert_batch_calls: Cell<u64>,
    pub host_grouped_gpu_waves: Cell<u64>,
    pub routed_product_pairs: Cell<u64>,
    pub pregate_pred: std::cell::RefCell<std::collections::HashMap<u32, Vec<u32>>>,
    pub pregate_hits8: Cell<u64>,
    pub pregate_hits16: Cell<u64>,
    pub pregate_total: Cell<u64>,
    pub mapped_gate_up_tiles: Cell<u64>,
    pub compact_rank_folds: Cell<u64>,
    pub compact_rank_saved_slots: Cell<u64>,
    pub routed_product_groups: Cell<u64>,
    pub host_plan: Cell<HostPlanCounters>,
    pub host_overlap: Cell<HostOverlapCounters>,
    #[cfg(feature = "inkling-host-experts")]
    host_worker: host_worker::HostWorker,
    pub host_expert_priority_sha256: Option<String>,
    pub host_expert_readback_ns: Cell<u64>,
    pub host_expert_compute_ns: Cell<u64>,
    pub host_prefill_profiled_layers: Cell<u64>,
    pub host_prefill_feedback_updates: Cell<u64>,
    pub host_expert_upload_submit_ns: Cell<u64>,
    pub host_expert_input_bytes: Cell<u64>,
    pub host_expert_output_bytes: Cell<u64>,
    exl3_options: Exl3ServingOptions,
    exl3_gpu_miss_floor_for_call: usize,
    exl3_reuse_for_request: bool,
    exl3_expert_major_for_request: bool,
    exl3_grouped_products_for_request: bool,
    exl3_mapped_gate_up_for_request: bool,
    expert_wave_pair_tile: Option<usize>,
    convolution_row_tile: u16,
    compact_rank_target: Option<usize>,
    host_prefill_max_uses: Option<usize>,
    host_prefill_cpu_bytes_per_pair: Option<std::num::NonZeroU64>,
    host_prefill_visit_profile: Option<HostVisitProfile>,
    host_prefill_overlap: Option<HostPrefillOverlap>,
    host_prefill_expert_batches: bool,
    wave_transfer_mode: wave_transfer::Mode,
    wave_transfer_streams: Option<wave_transfer::Streams>,
    pub(super) prof_enabled: bool,
    pub(super) prof_h2d_ns: Cell<u64>,
    pub(super) prof_gu_ns: Cell<u64>,
    pub(super) prof_dn_ns: Cell<u64>,
    pub(super) prof_eroute_ns: Cell<u64>,
    pub(super) prof_ed2h_ns: Cell<u64>,
    pub(super) prof_eswiglu_ns: Cell<u64>,
    #[cfg(feature = "inkling-host-experts")]
    registered_pages: Option<registered_wave::Pages>,
    pub registered_direct_bytes: Cell<u64>,
    pub registered_copy_ranges: Cell<u64>,
    pub registered_copy_submissions: Cell<u64>,
    pub registered_locked_bytes: Cell<u64>,
    pub registered_setup_ns: Cell<u64>,
    pub banked_upload_waves: Cell<u64>,
    pub batched_upload_waves: Cell<u64>,
    pub batched_upload_ranges: Cell<u64>,
    pub gathered_upload_waves: Cell<u64>,
    pub gathered_upload_bytes: Cell<u64>,
    pub gathered_file_bytes: Cell<u64>,
    pub gathered_file_reads: Cell<u64>,
    pub gathered_metadata_waves: Cell<u64>,
    pub gathered_metadata_bytes: Cell<u64>,
    pub gathered_wait_ns: Cell<u64>,
    pub gathered_prepare_ns: Cell<u64>,
    pub copy_stream_waves: Cell<u64>,
    pub first_four_layers: Cell<u64>,
    pub first_four_upload_bytes: Cell<u64>,
    pub first_four_promoted_bytes: Cell<u64>,
    exl3_decode_slots_for_request: bool,
    exl3_joint_decode_retention: bool,
    decode_visit_sessions: Option<(VisitScoring, Vec<(usize, u64)>)>,
    ranked_visit_layers: Cell<u64>,
    transition_hint_layers: Cell<u64>,
    pub deferred_retained_bytes: Cell<u64>,
    pub deferred_retained_layers: Cell<u64>,
    pub pinned_retained_bytes: Cell<u64>,
    pub pinned_retained_fills: Cell<u64>,
    pub pinned_retained_packs: Cell<u64>,
    pub retained_only_split_bytes: Cell<u64>,
    pub retained_only_split_layers: Cell<u64>,
    pub pinned_retained_prepare_ns: Cell<u64>,
    pub pinned_retained_wait_ns: Cell<u64>,
    exl3_prompt_retention: Option<decode_slots::PromptRetention>,
    exl3_segmented_for_request: bool,
    exl3_grouped_rows: bool,
    exl3_decode_gate_up: bool,
    exl3_plain_f16: bool,
    exl3_bf16_blocks: bool,
    bf16_block_bytes_saved: Cell<usize>,
    layer_graphs_enabled: bool,
    pre_attn_graphs: std::cell::RefCell<std::collections::HashMap<(usize, usize), CudaGraph>>,
    post_attn_graphs: std::cell::RefCell<std::collections::HashMap<(usize, usize, u64), CudaGraph>>,
    /// Bytes allocated through this handle.
    pub allocated: Cell<usize>,
}

fn dptr<T>(s: &CudaSlice<T>, st: &CudaStream) -> u64 {
    let (p, _g) = s.device_ptr(st);
    p
}

fn dptr_mut<T>(s: &mut CudaSlice<T>, st: &CudaStream) -> u64 {
    let (p, _g) = s.device_ptr_mut(st);
    p
}

fn kv_write_ptr(plane: &mut KvPlane, st: &CudaStream) -> u64 {
    let mut view = plane.as_view_mut();
    let (p, _guard) = view.device_ptr_mut(st);
    p
}

fn full_plane_reservation(bytes: usize, page: Option<usize>) -> Result<usize, String> {
    if let Some(page) = page.filter(|&p| on_demand_pays(bytes, 0, p)) {
        return bytes
            .div_ceil(page)
            .checked_mul(page)
            .ok_or("KV page rounding overflow".into());
    }
    Ok(bytes)
}

fn lendable_kv_bytes(reserved: usize, backed: usize, next_extent: usize, page: usize) -> usize {
    // Allow the on-demand mapper to run two granules beyond the incoming write.
    let wanted = next_extent
        .div_ceil(page)
        .saturating_add(2)
        .saturating_mul(page);
    reserved.saturating_sub(backed.max(wanted))
}

#[test]
fn lending_accounts_for_pending_growth_and_already_backed_pages() {
    assert_eq!(lendable_kv_bytes(1024, 0, 64, 64), 832);
    assert_eq!(lendable_kv_bytes(1024, 384, 65, 64), 640);
    assert_eq!(lendable_kv_bytes(1024, 256, 897, 64), 0);
    assert_eq!(lendable_kv_bytes(1024, 1024, 65, 64), 0);
}

#[test]
fn full_kv_pages_price_each_plane_and_keep_pooled_small_contexts() {
    let page = 2 << 20;
    assert_eq!(
        full_plane_reservation(page - 1, Some(page)).unwrap(),
        page - 1
    );
    assert_eq!(full_plane_reservation(page + 1, None).unwrap(), page + 1);
    assert_eq!(
        full_plane_reservation(page + 1, Some(page)).unwrap() * 16,
        page * 32
    );
    assert_eq!(
        full_plane_reservation(262144 * 1088, Some(page)).unwrap(),
        136 * page
    );
    assert!(full_plane_reservation(usize::MAX, Some(page)).is_err());
}

impl Dev {
    fn full_kv_page(&self) -> Result<Option<usize>, String> {
        if self.exl3_options.on_demand_full_kv {
            vmm_granularity_for(&self.st)
                .map(Some)
                .map_err(|e| e.to_string())
        } else {
            Ok(None)
        }
    }

    fn kv_plane(&self, bytes: usize, page: Option<usize>) -> Result<KvPlane, String> {
        if page.is_some_and(|p| on_demand_pays(bytes, 0, p)) {
            KvPlane::vmm_on_demand(self.st.clone(), bytes, 0)
                .map_err(|e| format!("on-demand full KV allocation: {e}"))
        } else {
            Ok(self.zeros(bytes)?.into())
        }
    }

    pub fn new(device: usize) -> Result<Self, String> {
        Self::with_exl3_options(device, Exl3ServingOptions::from_environment(false))
    }
    /// A control request can use the row-at-a-time path on the same loaded checkpoint.
    pub fn set_staged_prefill_reuse_for_request(
        &mut self,
        requested: Option<bool>,
    ) -> Result<(), String> {
        self.set_expert_prefill_for_request(requested, false)
    }

    pub fn set_expert_prefill_for_request(
        &mut self,
        requested: Option<bool>,
        expert_major: bool,
    ) -> Result<(), String> {
        let enabled = requested.unwrap_or(self.exl3_options.reuse_staged_prefill);
        if enabled && !self.exl3_options.reuse_staged_prefill {
            return Err("staged prefill reuse was not enabled for this model".into());
        }
        if expert_major && !enabled {
            return Err("expert-major prefill requires staged prefill reuse".into());
        }
        self.wave_transfer_mode = wave_transfer::Mode::Single;
        self.exl3_expert_major_for_request = expert_major;
        self.exl3_grouped_products_for_request = false;
        self.exl3_mapped_gate_up_for_request = false;
        self.expert_wave_pair_tile = None;
        self.convolution_row_tile = 0;
        self.compact_rank_target = None;
        self.host_prefill_max_uses = None;
        self.host_prefill_cpu_bytes_per_pair = None;
        self.host_prefill_visit_profile = None;
        self.host_prefill_overlap = None;
        self.host_prefill_expert_batches = false;
        self.exl3_reuse_for_request = enabled;
        Ok(())
    }

    pub fn set_expert_wave_transfer(&mut self, name: Option<&str>) -> Result<(), String> {
        let mode = wave_transfer::Mode::parse(name)?;
        if mode == wave_transfer::Mode::FirstFour {
            return Err("first_four requires eight joint decode sessions".into());
        }
        self.configure_expert_transfer(mode)
    }

    fn configure_expert_transfer(&mut self, mode: wave_transfer::Mode) -> Result<(), String> {
        if mode != wave_transfer::Mode::Single && !self.exl3_expert_major_for_request {
            return Err("banked expert uploads require expert-major prefill".into());
        }
        if (mode.batches() || mode == wave_transfer::Mode::GatherRegisteredBatch)
            && !wave_copy::available()
        {
            return Err("the CUDA driver does not provide batched expert copies".into());
        }
        if mode.overlaps() && self.wave_transfer_streams.is_none() {
            self.wave_transfer_streams = Some(
                wave_transfer::Streams::new(&self.st)
                    .map_err(|e| format!("create expert upload stream: {e:?}"))?,
            );
        }
        #[cfg(feature = "inkling-host-experts")]
        if mode.registered() {
            let pages = self
                .registered_pages
                .as_mut()
                .ok_or("registered transfer requires MEMRA_INKLING_EXL3_REGISTRATION_MAP")?;
            if self.registered_locked_bytes.get() == 0 {
                let start = std::time::Instant::now();
                pages.enable(self.st.context())?;
                self.registered_locked_bytes.set(pages.bytes as u64);
                self.registered_setup_ns
                    .set(start.elapsed().as_nanos() as u64);
            }
        }
        self.wave_transfer_mode = mode;
        Ok(())
    }

    pub fn set_segmented_uploads_for_request(&mut self, override_value: Option<bool>) {
        self.exl3_segmented_for_request =
            override_value.unwrap_or(self.exl3_options.segmented_uploads);
    }

    pub fn set_grouped_expert_products_for_request(&mut self, enabled: bool) -> Result<(), String> {
        if enabled && !(self.exl3_expert_major_for_request && self.exl3_options.warp_layout) {
            return Err(
                "grouped_expert_products requires expert-major prefill and warp layout".into(),
            );
        }
        self.exl3_grouped_products_for_request = enabled;
        Ok(())
    }

    pub fn set_mapped_gate_up_for_request(&mut self, enabled: bool) {
        self.exl3_mapped_gate_up_for_request = enabled;
    }

    pub fn with_exl3_options(device: usize, options: Exl3ServingOptions) -> Result<Self, String> {
        if options.max_host_ranks() > 8 || options.single_decode_gpu_miss_floor > 8 {
            return Err("EXL3 host expert rank limit is eight".into());
        }
        if options.max_host_ranks() > 0 && !host_experts::available() {
            return Err("EXL3 host ranks require the inkling-host-experts build and an AVX-512 VNNI Linux CPU".into());
        }
        let ctx = CudaContext::new(device).map_err(|e| format!("cuda context: {e:?}"))?;
        // Graph-captured decode uses one stream. Banked eager prefill orders its copy stream explicitly.
        unsafe { ctx.disable_event_tracking() };
        // a created stream: the legacy default stream cannot be captured into a graph
        let st = ctx
            .new_stream()
            .map_err(|e| format!("cuda stream: {e:?}"))?;
        Ok(Self::on_with_options(st, options))
    }

    /// The driver's free and total bytes (`cuMemGetInfo`), the only headroom figure that counts
    /// the CUDA context and fragmentation (LAW:measure-driver-free-not-nvidia-smi).
    pub fn driver_free(&self) -> Result<(usize, usize), String> {
        self.st
            .context()
            .mem_get_info()
            .map_err(|e| format!("mem_get_info: {e:?}"))
    }

    /// A handle on an existing stream (the kernel-check binary's engine).
    pub fn on(st: Arc<CudaStream>) -> Self {
        Self::on_with_options(st, Exl3ServingOptions::from_environment(false))
    }

    fn on_with_options(st: Arc<CudaStream>, exl3_options: Exl3ServingOptions) -> Self {
        Self {
            st,
            launches: Cell::new(0),
            small_bf16_plan: SmallBf16Plan::default(),
            host_router_threads: 0,
            host_router: host_router::Runtime::default(),
            host_router_counters: Cell::default(),
            joint_q8_attention: false,
            joint_q8_layers: Cell::new(0),
            small_bf16_projections: Cell::new(0),
            grouped_bf16_launches: Cell::new(0),
            window_backup_bytes: Cell::new(0),
            copies: Cell::new(0),
            round_trips: Cell::new(0),
            host_expert_pairs: Cell::new(0),
            host_expert_waves: Cell::new(0),
            host_expert_batch_calls: Cell::new(0),
            host_grouped_gpu_waves: Cell::new(0),
            routed_product_pairs: Cell::new(0),
            pregate_pred: std::cell::RefCell::new(std::collections::HashMap::new()),
            pregate_hits8: Cell::new(0),
            pregate_hits16: Cell::new(0),
            pregate_total: Cell::new(0),
            mapped_gate_up_tiles: Cell::new(0),
            compact_rank_folds: Cell::new(0),
            compact_rank_saved_slots: Cell::new(0),
            routed_product_groups: Cell::new(0),
            host_plan: Cell::new(HostPlanCounters::default()),
            host_overlap: Cell::default(),
            #[cfg(feature = "inkling-host-experts")]
            host_worker: host_worker::HostWorker::default(),
            host_expert_priority_sha256: None,
            host_expert_readback_ns: Cell::new(0),
            host_expert_compute_ns: Cell::new(0),
            host_prefill_profiled_layers: Cell::new(0),
            host_prefill_feedback_updates: Cell::new(0),
            host_expert_upload_submit_ns: Cell::new(0),
            host_expert_input_bytes: Cell::new(0),
            host_expert_output_bytes: Cell::new(0),
            exl3_options,
            exl3_gpu_miss_floor_for_call: 0,
            exl3_reuse_for_request: exl3_options.reuse_staged_prefill,
            exl3_expert_major_for_request: false,
            exl3_grouped_products_for_request: false,
            exl3_mapped_gate_up_for_request: false,
            expert_wave_pair_tile: None,
            convolution_row_tile: 0,
            compact_rank_target: None,
            host_prefill_max_uses: None,
            host_prefill_cpu_bytes_per_pair: None,
            host_prefill_visit_profile: None,
            host_prefill_overlap: None,
            host_prefill_expert_batches: false,
            wave_transfer_mode: wave_transfer::Mode::Single,
            wave_transfer_streams: None,
            prof_enabled: std::env::var_os("MEMRA_INKLING_PROFILE").is_some(),
            prof_h2d_ns: Cell::new(0),
            prof_gu_ns: Cell::new(0),
            prof_dn_ns: Cell::new(0),
            prof_eroute_ns: Cell::new(0),
            prof_ed2h_ns: Cell::new(0),
            prof_eswiglu_ns: Cell::new(0),
            #[cfg(feature = "inkling-host-experts")]
            registered_pages: None,
            registered_direct_bytes: Cell::default(),
            registered_copy_ranges: Cell::default(),
            registered_copy_submissions: Cell::default(),
            registered_locked_bytes: Cell::default(),
            registered_setup_ns: Cell::default(),
            banked_upload_waves: Cell::default(),
            batched_upload_waves: Cell::default(),
            batched_upload_ranges: Cell::default(),
            gathered_upload_waves: Cell::default(),
            gathered_upload_bytes: Cell::default(),
            gathered_file_bytes: Cell::default(),
            gathered_file_reads: Cell::default(),
            gathered_metadata_waves: Cell::default(),
            gathered_metadata_bytes: Cell::default(),
            gathered_wait_ns: Cell::default(),
            gathered_prepare_ns: Cell::default(),
            copy_stream_waves: Cell::default(),
            first_four_layers: Cell::default(),
            first_four_upload_bytes: Cell::default(),
            first_four_promoted_bytes: Cell::default(),
            exl3_decode_slots_for_request: true,
            exl3_joint_decode_retention: false,
            decode_visit_sessions: None,
            ranked_visit_layers: Cell::new(0),
            transition_hint_layers: Cell::new(0),
            deferred_retained_bytes: Cell::new(0),
            deferred_retained_layers: Cell::new(0),
            pinned_retained_bytes: Cell::new(0),
            pinned_retained_fills: Cell::new(0),
            pinned_retained_packs: Cell::new(0),
            retained_only_split_bytes: Cell::new(0),
            retained_only_split_layers: Cell::new(0),
            pinned_retained_prepare_ns: Cell::new(0),
            pinned_retained_wait_ns: Cell::new(0),
            exl3_prompt_retention: None,
            exl3_segmented_for_request: exl3_options.segmented_uploads,
            exl3_grouped_rows: std::env::var("MEMRA_INKLING_EXL3_GROUPED_ROWS").as_deref()
                == Ok("1"),
            exl3_decode_gate_up: std::env::var("MEMRA_INKLING_EXL3_DECODE_GATE_UP").as_deref()
                != Ok("0"),
            exl3_plain_f16: false,
            exl3_bf16_blocks: false,
            bf16_block_bytes_saved: Cell::new(0),
            layer_graphs_enabled: std::env::var("MEMRA_INKLING_LAYER_GRAPHS").as_deref() != Ok("0"),
            pre_attn_graphs: std::cell::RefCell::new(std::collections::HashMap::new()),
            post_attn_graphs: std::cell::RefCell::new(std::collections::HashMap::new()),
            allocated: Cell::new(0),
        }
    }

    fn bind(&self) -> Result<(), String> {
        self.st
            .context()
            .bind_to_thread()
            .map_err(|e| format!("bind: {e:?}"))
    }

    fn sp(&self) -> *mut c_void {
        self.st.cu_stream() as *mut c_void
    }

    pub fn up<T: cudarc::driver::DeviceRepr>(&self, v: &[T]) -> Result<CudaSlice<T>, String> {
        self.allocated
            .set(self.allocated.get() + std::mem::size_of_val(v));
        self.st.clone_htod(v).map_err(|e| format!("htod: {e:?}"))
    }

    pub fn zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        n: usize,
    ) -> Result<CudaSlice<T>, String> {
        self.allocated
            .set(self.allocated.get() + n * std::mem::size_of::<T>());
        self.st
            .alloc_zeros::<T>(n.max(1))
            .map_err(|e| format!("alloc of {n}: {e:?}"))
    }

    /// The first `n` elements at element offset `at`.
    pub fn down<T: cudarc::driver::DeviceRepr + Default + Clone>(
        &self,
        v: &CudaSlice<T>,
        at: usize,
        n: usize,
    ) -> Result<Vec<T>, String> {
        let view = v
            .try_slice(at..at + n)
            .ok_or_else(|| format!("download of {n} at {at} past a buffer of {}", v.len()))?;
        let out = self
            .st
            .clone_dtoh(&view)
            .map_err(|e| format!("dtoh: {e:?}"))?;
        self.sync()?;
        Ok(out)
    }

    fn put<T: cudarc::driver::DeviceRepr>(
        &self,
        host: &[T],
        dst: &mut CudaSlice<T>,
    ) -> Result<(), String> {
        let mut view = dst
            .try_slice_mut(0..host.len())
            .ok_or_else(|| format!("upload of {} into a buffer of {}", host.len(), 0))?;
        self.st
            .memcpy_htod(host, &mut view)
            .map_err(|e| format!("htod: {e:?}"))
    }

    pub fn sync(&self) -> Result<(), String> {
        self.st.synchronize().map_err(|e| format!("sync: {e:?}"))
    }

    pub fn reset_counters(&self) {
        self.launches.set(0);
        self.small_bf16_projections.set(0);
        self.grouped_bf16_launches.set(0);
        self.joint_q8_layers.set(0);
        self.window_backup_bytes.set(0);
        self.copies.set(0);
        self.round_trips.set(0);
        self.host_expert_pairs.set(0);
        self.host_expert_waves.set(0);
        self.host_expert_batch_calls.set(0);
        self.host_grouped_gpu_waves.set(0);
        self.routed_product_pairs.set(0);
        self.mapped_gate_up_tiles.set(0);
        self.compact_rank_folds.set(0);
        self.compact_rank_saved_slots.set(0);
        self.routed_product_groups.set(0);
        self.host_plan.set(HostPlanCounters::default());
        self.host_overlap.set(HostOverlapCounters::default());
        self.host_expert_readback_ns.set(0);
        self.host_expert_compute_ns.set(0);
        self.host_prefill_profiled_layers.set(0);
        self.host_prefill_feedback_updates.set(0);
        self.host_expert_upload_submit_ns.set(0);
        self.host_expert_input_bytes.set(0);
        self.host_expert_output_bytes.set(0);
    }

    fn launched(&self, name: &str, rc: i32) -> Result<(), String> {
        self.launches.set(self.launches.get() + 1);
        ck(name, rc)
    }

    /// f32 rows `src` to `dst` (`n` elements).
    fn copy(&self, dst: &mut CudaSlice<f32>, src: &CudaSlice<f32>, n: usize) -> Result<(), String> {
        self.copies.set(self.copies.get() + 1);
        let st = &self.st;
        ck("memra_ink2g_copy", unsafe {
            ffi::memra_ink2g_copy(
                dptr_mut(dst, st) as *mut c_void,
                dptr(src, st) as *const c_void,
                (n * 4) as i64,
                self.sp(),
            )
        })
    }
}

// ---- the checkpoint ----------------------------------------------------------------------------

/// The checkpoint directory: the shard index plus the pack's auxiliary tensor files.
pub struct Ckpt {
    pub st: StModel,
    /// The pack's tensor contract bound against the census of every file (shards and auxiliary
    /// files) before any upload: missing, unexpected, ambiguous, wrong-shape and wrong-quant
    /// tensors are refused here, and every name the loader reads must be one it binds.
    pub binding: memra_gguf::checkpoint_binding::CheckpointBinding,
    /// The plan the contract was compiled for; `Route::load` refuses another.
    plan: ModelPlan,
    /// Every header the census was built from (shards and auxiliary files).
    headers: BTreeMap<String, memra_gguf::safetensors::StInfo>,
    pack: &'static memra_gguf::model_packs::ModelPack,
    /// `(prefix, model)` of each auxiliary file the pack names (the drafter's `mtp.safetensors`).
    pub auxiliary: Vec<(&'static str, StModel)>,
    pub bytes_read: Cell<usize>,
}

fn bf16_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

fn le_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

impl Ckpt {
    /// Opens the shard index and every auxiliary tensor file `pack` declares. A declared file
    /// that is missing is an error: the contract owns its tensors.
    pub fn open(
        dir: &std::path::Path,
        pack: &'static memra_gguf::model_packs::ModelPack,
        cfg: &memra_gguf::config::ModelConfig,
        plan: &ModelPlan,
    ) -> Result<Self, String> {
        let st = StModel::open(dir).map_err(|e| format!("open {}: {e}", dir.display()))?;
        let mut headers: BTreeMap<String, memra_gguf::safetensors::StInfo> = BTreeMap::new();
        for name in st.names() {
            let info = st.info(name).ok_or_else(|| format!("{name}: no header"))?;
            headers.insert(name.clone(), info.clone());
        }
        let mut auxiliary = Vec::new();
        for aux in pack.auxiliary_files {
            let path = dir.join(aux.file);
            let model =
                StModel::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
            for name in model.names() {
                let info = model
                    .info(name)
                    .ok_or_else(|| format!("{name}: no header"))?;
                let full = format!("{}{name}", aux.prefix);
                if headers.insert(full.clone(), info.clone()).is_some() {
                    return Err(format!(
                        "tensor {full} of {} collides with an indexed tensor",
                        aux.file
                    ));
                }
            }
            auxiliary.push((aux.prefix, model));
        }
        let census = memra_gguf::source::census_from_safetensors_headers(&headers)?;
        let binding = memra_gguf::checkpoint_binding::bind_census(Some(pack), cfg, plan, &census)
            .map_err(|e| format!("tensor contract: {e}"))?;
        Ok(Self {
            st,
            binding,
            plan: plan.clone(),
            headers,
            pack,
            auxiliary,
            bytes_read: Cell::new(0),
        })
    }

    /// The binding's red arms: censuses the contract must refuse (one extra tensor, one missing,
    /// one shape changed, one dtype substituted) and names the loader must not read. Lines to
    /// print and the number of arms that were not refused.
    pub fn contract_red_arms(
        &self,
        cfg: &memra_gguf::config::ModelConfig,
    ) -> Result<(Vec<String>, usize), String> {
        use memra_gguf::checkpoint_binding::bind_census;
        use memra_gguf::source::census_from_safetensors_headers;
        let mut lines = Vec::new();
        let mut fails = 0;
        let mut arm = |name: &str, headers: BTreeMap<String, memra_gguf::safetensors::StInfo>| {
            let verdict = census_from_safetensors_headers(&headers).and_then(|census| {
                bind_census(Some(self.pack), cfg, &self.plan, &census).map_err(|e| e.to_string())
            });
            match verdict {
                Ok(_) => {
                    fails += 1;
                    lines.push(format!("contract red arm {name}: ACCEPTED FAIL"));
                }
                Err(e) => lines.push(format!(
                    "contract red arm {name}: refused ({}) OK",
                    e.chars().take(160).collect::<String>()
                )),
            }
        };
        let (first, info) = self
            .headers
            .iter()
            .find(|(n, i)| n.starts_with("model.llm.layers.0.") && i.dtype == "BF16")
            .map(|(n, i)| (n.clone(), i.clone()))
            .ok_or("no BF16 tensor in layer 0")?;
        let mut extra = self.headers.clone();
        extra.insert("model.llm.layers.0.extra_proj.weight".into(), info.clone());
        arm("extra tensor", extra);
        let mut missing = self.headers.clone();
        missing.remove(&first);
        arm(&format!("missing {first}"), missing);
        let mut shaped = self.headers.clone();
        if let Some(i) = shaped.get_mut(&first) {
            i.shape[0] += 1;
        }
        arm(&format!("shape of {first}"), shaped);
        let mut typed = self.headers.clone();
        if let Some(i) = typed.get_mut(&first) {
            i.dtype = "F16".into();
        }
        arm(&format!("dtype of {first}"), typed);
        for name in [
            "model.llm.layers.0.extra_proj.weight",
            "model.llm.embed_tokens.weight",
        ] {
            match self.contracted(name) {
                Ok(()) => {
                    fails += 1;
                    lines.push(format!("loader read of {name}: ACCEPTED FAIL"));
                }
                Err(_) => lines.push(format!("loader read of {name}: refused OK")),
            }
        }
        match self.contracted(&first) {
            Ok(()) => lines.push(format!("loader read of {first}: bound OK")),
            Err(e) => {
                fails += 1;
                lines.push(format!("loader read of {first}: {e} FAIL"));
            }
        }
        Ok((lines, fails))
    }

    /// `name` is a tensor the bound contract owns, or a quantization plane of one.
    fn contracted(&self, name: &str) -> Result<(), String> {
        let bound = |n: &str| {
            self.binding
                .bound
                .tensors
                .get(&memra_gguf::model_packs::inkling2::semantic_tensor_id(n))
                .is_some_and(|t| t.checkpoint_names.iter().any(|c| c == n))
        };
        if bound(name) {
            return Ok(());
        }
        for plane in ["_scale", "_amax", "_outer_scale_denominator"] {
            if name.strip_suffix(plane).is_some_and(bound) {
                return Ok(());
            }
        }
        Err(format!(
            "{name} is not a tensor the bound inkling2 contract owns: the loader reads only what the contract binds"
        ))
    }

    fn shaped(
        &self,
        name: &str,
        dtypes: &[&str],
        shape: &[usize],
    ) -> Result<(&str, &[u8]), String> {
        self.contracted(name)?;
        let (info, bytes) = self
            .st
            .raw(name)
            .ok_or_else(|| format!("the checkpoint has no tensor {name}"))?;
        // The bound contract has checked the storage and shape of every tensor; the loader's own
        // expectation is an assertion that the two agree.
        debug_assert!(
            dtypes.contains(&info.dtype.as_str())
                && info
                    .shape
                    .iter()
                    .map(|v| *v as usize)
                    .eq(shape.iter().copied()),
            "{name}: {} {:?} in the checkpoint, the loader expects {dtypes:?} {shape:?}",
            info.dtype,
            info.shape
        );
        self.bytes_read.set(self.bytes_read.get() + bytes.len());
        Ok((info.dtype.as_str(), bytes))
    }

    /// A BF16 or F32 tensor as its exact f32 values.
    pub fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let (dtype, bytes) = self.shaped(name, &["BF16", "F32"], shape)?;
        Ok(if dtype == "BF16" {
            bf16_to_f32(bytes)
        } else {
            le_f32(bytes)
        })
    }
}

/// NVFP4's per-expert amax and outer-scale denominator must be finite and positive: the weight's
/// global scale is amax / denominator, and anything else is not a weight.
fn check_nvfp4_globals(name: &str, amax: &[f32], denominator: f32) -> Result<(), String> {
    if let Some((e, a)) = amax
        .iter()
        .enumerate()
        .find(|(_, a)| !a.is_finite() || **a <= 0.0)
    {
        return Err(format!(
            "{name}_amax[{e}] = {a}: an NVFP4 amax is finite and positive"
        ));
    }
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(format!(
            "{name}_outer_scale_denominator = {denominator}: finite and positive"
        ));
    }
    Ok(())
}

/// An E8M0 (ue8m0) scale byte of 0xFF is NaN; a scale grid holding one is refused.
fn check_ue8m0(name: &str, scales: &[u8]) -> Result<(), String> {
    match scales.iter().position(|s| *s == 0xFF) {
        Some(at) => Err(format!("{name}_scale byte {at} is 0xFF, the E8M0 NaN code")),
        None => Ok(()),
    }
}

/// One projection of a layer's stacked experts, in the stored bytes.
struct Bank {
    fmt: i32,
    data: CudaSlice<u8>,
    scales: CudaSlice<u8>,
    /// Per-expert amax (NVFP4; one unused element for MXFP8).
    amax: CudaSlice<f32>,
    denom: f32,
    n: usize,
    k: usize,
}

impl Bank {
    fn load(
        ck: &Ckpt,
        dev: &Dev,
        name: &str,
        format: ExpertWeightFormat,
        experts: usize,
        n: usize,
        k: usize,
    ) -> Result<Self, String> {
        let nan = |bytes: &[u8]| bytes.iter().any(|b| b & 0x7f == 0x7f);
        match format {
            ExpertWeightFormat::Nvfp4Amax => {
                if !k.is_multiple_of(16) {
                    return Err(format!("{name}: NVFP4 rows are whole blocks of 16"));
                }
                let codes = ck.shaped(name, &["U8"], &[experts, n, k / 2])?.1;
                let scales = ck
                    .shaped(
                        &format!("{name}_scale"),
                        &["F8_E4M3"],
                        &[experts, n, k / 16],
                    )?
                    .1;
                if nan(scales) {
                    return Err(format!("{name}_scale holds an e4m3 NaN code"));
                }
                let amax = ck.f32s(&format!("{name}_amax"), &[experts])?;
                let denom = ck.f32s(&format!("{name}_outer_scale_denominator"), &[1])?[0];
                check_nvfp4_globals(name, &amax, denom)?;
                Ok(Self {
                    fmt: FMT_NVFP4,
                    data: dev.up(codes)?,
                    scales: dev.up(scales)?,
                    amax: dev.up(&amax)?,
                    denom,
                    n,
                    k,
                })
            }
            ExpertWeightFormat::Mxfp8Row32 => {
                if !k.is_multiple_of(32) {
                    return Err(format!("{name}: MXFP8 rows are whole blocks of 32"));
                }
                let values = ck.shaped(name, &["F8_E4M3"], &[experts, n, k])?.1;
                if nan(values) {
                    return Err(format!("{name} holds an e4m3 NaN code"));
                }
                let scales = ck
                    .shaped(&format!("{name}_scale"), &["U8"], &[experts, n, k / 32])?
                    .1;
                check_ue8m0(name, scales)?;
                Ok(Self {
                    fmt: FMT_MXFP8,
                    data: dev.up(values)?,
                    scales: dev.up(scales)?,
                    amax: dev.up(&[1.0f32])?,
                    denom: 1.0,
                    n,
                    k,
                })
            }
        }
    }

    fn strides(&self) -> (i64, i64) {
        match self.fmt {
            FMT_NVFP4 => ((self.n * self.k / 2) as i64, (self.n * self.k / 16) as i64),
            _ => ((self.n * self.k) as i64, (self.n * self.k / 32) as i64),
        }
    }
}

struct ConvW {
    /// Static: `[channels, kernel]`, oldest input first. Dynamic: `[kernel, channels]` by lag.
    taps: CudaSlice<f32>,
    /// Dynamic taps: the BF16 projection `[groups * kernel, hidden]` and its group count.
    dynamic: Option<(Matrix, usize)>,
    kernel: usize,
    channels: usize,
}

struct CtrlW {
    down: CudaSlice<u8>,
    forget: CudaSlice<u8>,
    gain: CudaSlice<u8>,
}

/// One physical layer's weights on the device.
struct LayerW<'a> {
    /// One norm (shared) or three (q, k, v).
    norms: Vec<CudaSlice<f32>>,
    /// The attention mix queries and their count (none on the first layer).
    attn_queries: Option<(CudaSlice<f32>, usize)>,
    wq: Matrix,
    wr: Matrix,
    sink: Matrix,
    gate: Matrix,
    wk: Matrix,
    wv: Matrix,
    wo: Matrix,
    q_scale: Option<CudaSlice<f32>>,
    r_scale: Option<CudaSlice<f32>>,
    table: CudaSlice<f32>,
    kconv: ConvW,
    vconv: ConvW,
    oconv: ConvW,
    mconv: ConvW,
    mlp_query: CudaSlice<f32>,
    mlp_norm: CudaSlice<f32>,
    router_w: Matrix,
    host_router: host_router::Matrix<'a>,
    router_b: Option<CudaSlice<f32>>,
    experts: LayerExperts<'a>,
    /// Controllers in `[q, k, v, mlp]` order and the layer's four message queries `[4, hidden]`.
    ctrl: Option<(Vec<CtrlW>, CudaSlice<f32>)>,
}

struct SlotState {
    kc: KvPlane,
    vc: KvPlane,
    kv_format: KvLayout,
    /// Rows the cache holds: the context for a full slot, a ring for a sliding one.
    cap: usize,
    /// K, V, attention output, MLP output: two buffers each. `Route::parity` names the committed
    /// one; a call writes the other and the route swaps only when the whole call succeeded.
    conv: [[CudaSlice<f32>; 2]; 4],
}

struct SavedWindowRows {
    session: usize,
    layer: usize,
    first_row: usize,
    keys: Vec<u8>,
    values: Vec<u8>,
}

impl SlotState {
    fn convolution_bytes(&self) -> usize {
        self.conv
            .iter()
            .flatten()
            .map(|c| c.len() * size_of::<f32>())
            .sum()
    }
}

/// The old history followed by speculative inputs, in chronological order for each convolution.
/// After accepting `n` input rows, its history begins at `offset + n * channels`.
struct VerifyPrefixes {
    data: CudaSlice<f32>,
    rows: usize,
    offsets: Vec<[(usize, usize); 4]>,
}

/// Product dispatch for one joint decode wave. The default uses separate projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JointExpertProducts {
    pub grouped_expert_products: bool,
    pub mapped_gate_up: bool,
}

/// Only request-local storage is banked. Weight tables, routing cache and work buffers
/// stay shared by all sessions. Expert-bank transfers join the compute stream before use.
struct SavedRequest {
    slots: Vec<SlotState>,
    context: usize,
    position: u64,
    parity: usize,
    graphs: [Option<CudaGraph>; 2],
    warm: [bool; 2],
}

/// Consecutive work-buffer rows belonging to one request's KV and convolution history.
#[derive(Clone, Copy)]
struct SessionSpan {
    saved: Option<usize>,
    first: usize,
    rows: usize,
    position: u64,
    parity: usize,
}

impl SessionSpan {
    fn row_ptr(self, base: u64, width: usize) -> u64 {
        base + (self.first * width * size_of::<f32>()) as u64
    }

    fn state<'s>(
        self,
        layer: usize,
        active: &'s mut [SlotState],
        sessions: &'s mut [Option<SavedRequest>],
    ) -> &'s mut SlotState {
        match self.saved {
            Some(id) => {
                &mut sessions[id]
                    .as_mut()
                    .expect("validated inactive session")
                    .slots[layer]
            }
            None => &mut active[layer],
        }
    }
}

/// What a caller can read out of a call, per slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tap {
    /// The stream after attention (the input of the MLP depth mix), `[rows, hidden]`.
    ResidAttn,
    /// The slot's output, `[rows, hidden]`.
    ResidFfn,
    /// The MoE input (after the mix, the controller and the norm), `[rows, hidden]`.
    MoeIn,
    /// The MoE output before its short convolution, `[rows, hidden]`.
    MoeOut,
    /// The router's own weights in rank order, `[rows, top_k]`.
    RouteWeights,
    /// The router's margin: key of the last pick minus key of the first one left out, `[rows]`.
    RouteMargin,
    /// Attention probe (only for a slot `Observer::attn_probe` names): the clipped and scaled
    /// queries `[rows, heads * dim]`, the relative-position inputs `[rows, heads * rank]`, the
    /// sink logits `[rows, heads]`, the bias table `[rank, extent]`, the slot's whole key and
    /// value caches `[cap, kv_heads * dim]` and the attention output before the gate.
    AttnQ,
    AttnRel,
    AttnSink,
    AttnTable,
    AttnKeys,
    AttnValues,
    AttnOut,
}

/// A caller's view into a call.
pub trait Observer {
    /// Which float taps to download.
    fn wants(&self, tap: Tap) -> bool;
    fn floats(&mut self, slot: u32, tap: Tap, data: &[f32]);
    /// Download the attention probe taps of this slot.
    fn attn_probe(&self, _slot: u32) -> bool {
        false
    }
    /// The router's own picks in rank order, `[rows, top_k]`.
    fn picks(&mut self, slot: u32, ids: &[u32]);
    /// Picks and weights to run instead of the router's (`[rows, top_k]` each), or `None`.
    fn forced(&mut self, slot: u32, rows: usize) -> Option<(Vec<u32>, Vec<f32>)>;
    /// An MoE input to run instead of the computed one (`[rows, hidden]`), or `None`.
    fn forced_moe_in(&mut self, _slot: u32, _rows: usize) -> Option<Vec<f32>> {
        None
    }
}

/// Which rows of a call get logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Head {
    /// No logits (a prefill chunk before the last).
    None,
    /// The last row: argmax only.
    LastArgmax,
    /// Every row: logits and argmax.
    All,
    /// Every row: argmax only, for greedy draft verification.
    AllArgmax,
}

pub struct CallOut {
    /// Argmax per row that got a head.
    pub argmax: Vec<u32>,
    /// `[rows, kept vocabulary]` for `Head::All`.
    pub logits: Vec<f32>,
}

/// Native timings for a bounded, greedy continuation of an already occupied prefix.
pub struct SuffixTiming {
    pub tokens: Vec<u32>,
    pub first_token_s: f64,
    pub elapsed_s: f64,
    pub saved_convolution_bytes: usize,
    pub saved_window_bytes: usize,
}

fn checked_suffix_writes(
    position: u64,
    context: usize,
    chunk: usize,
    prompt: usize,
    width: usize,
    generated: usize,
) -> Result<usize, String> {
    if prompt == 0 || generated == 0 || width == 0 || width > chunk {
        return Err(
            "suffix probe needs a prompt, a generated token and a valid prefill width".into(),
        );
    }
    let writes = prompt
        .checked_add(generated - 1)
        .ok_or("suffix length overflow")?;
    if writes > chunk
        || position
            .checked_add(writes as u64)
            .is_none_or(|end| end > context as u64)
    {
        return Err("suffix probe exceeds the protected KV span or remaining context".into());
    }
    Ok(writes)
}

#[test]
fn suffix_probe_bounds_all_forward_writes_including_decode() {
    for chunk in [1, 16, 1024] {
        let context = 262144;
        let start = (context - chunk) as u64;
        assert_eq!(
            checked_suffix_writes(start, context, chunk, chunk, 1, 1),
            Ok(chunk)
        );
        assert_eq!(
            checked_suffix_writes(start, context, chunk, 1, chunk, chunk),
            Ok(chunk)
        );
        assert!(checked_suffix_writes(start, context, chunk, chunk, 1, 2).is_err());
        assert!(checked_suffix_writes(start + 1, context, chunk, 1, chunk, chunk).is_err());
        assert!(checked_suffix_writes(start, context, chunk, usize::MAX, 1, 2).is_err());
        assert!(checked_suffix_writes(u64::MAX, context, chunk, 1, 1, 1).is_err());
        for (prompt, width, generated) in [(0, 1, 1), (1, 0, 1), (1, chunk + 1, 1), (1, 1, 0)] {
            assert!(
                checked_suffix_writes(start, context, chunk, prompt, width, generated).is_err()
            );
        }
    }
}

/// Consecutive input tokens for a single admitted session. When requested, only
/// the last token produces a vocabulary head. The position guards against stale appends.
pub struct SessionChunk<'a> {
    pub session: usize,
    pub position: u64,
    pub tokens: &'a [u32],
    pub emit: bool,
}

fn head_ranges(
    rows: usize,
    head: Head,
    selected: Option<&[usize]>,
) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let first = match head {
        Head::None => rows,
        Head::LastArgmax => rows - 1,
        Head::All | Head::AllArgmax => 0,
    };
    selected.is_none().then_some(first..rows).into_iter().chain(
        selected
            .unwrap_or_default()
            .chunk_by(|a, b| a + 1 == *b)
            .map(|run| run[0]..run[run.len() - 1] + 1),
    )
}

#[test]
#[allow(clippy::single_range_in_vec_init)]
fn session_heads_group_only_requested_rows() {
    assert_eq!(
        head_ranges(10, Head::All, Some(&[2, 6, 7, 9])).collect::<Vec<_>>(),
        [2..3, 6..8, 9..10]
    );
    assert_eq!(head_ranges(10, Head::All, Some(&[])).count(), 0);
    assert_eq!(
        head_ranges(10, Head::LastArgmax, None).collect::<Vec<_>>(),
        [9..10]
    );
    assert_eq!(
        head_ranges(10, Head::AllArgmax, None).collect::<Vec<_>>(),
        [0..10]
    );
}

/// Q writes into its dedicated buffer. K and V can reuse two mix planes before the
/// attention output projection writes the mix buffer again. For a three-way mix,
/// each takes the previous input's plane after its norm has read it. For a shared
/// mix, leave the first plane intact until all three norms have consumed it.
fn qkv_norm_targets(normalized: u64, mixed: u64, stride: u64, src: [u64; 3]) -> [u64; 3] {
    let key = if src[1] == mixed {
        mixed + stride
    } else {
        mixed
    };
    [normalized, key, key + stride]
}

struct Work {
    exl: Option<exl3::Scratch>,
    h: CudaSlice<f32>,
    prelude: CudaSlice<f32>,
    bank_h: CudaSlice<f32>,
    /// One block buffer per slot that starts a block.
    blocks: BTreeMap<u32, CudaSlice<f32>>,
    /// Sequential outputs on the route stream: attention mix and projection, then MLP mix and output.
    mixed: CudaSlice<f32>,
    xc: CudaSlice<f32>,
    /// First attention norm, then the MLP input and final head input.
    normalized: CudaSlice<f32>,
    msg: CudaSlice<f32>,
    projection_layout: ProjectionLayout,
    packed_score_words: usize,
    /// Attention planes, router logits, then rank-ordered expert down outputs.
    projection_work: CudaSlice<f32>,
    ids: CudaSlice<u32>,
    wts: CudaSlice<f32>,
    margin: CudaSlice<f32>,
    tiles: CudaSlice<u32>,
    gu: CudaSlice<f32>,
    act: CudaSlice<f32>,
    /// f64 scratch of the split mix and controller (rows x 128)
    dscr: CudaSlice<f64>,
    /// the call's position on the device (the kernels that read a position take it from here)
    posd: CudaSlice<i64>,
    /// f64 scores of a decode step's split attention: [heads][asc_ld], asc_ld the most keys a row
    /// attends (the largest window, or the context)
    asc_ld: usize,
    logits: CudaSlice<f32>,
    best: CudaSlice<u32>,
    tok: CudaSlice<u32>,
    /// the declared expert program
    dq: DeclaredWork,
}

/// The route's memory at load: what it allocated by class, and what the driver reported.
#[derive(Debug, Clone, Default)]
pub struct MemoryAccount {
    pub device_total: usize,
    /// Driver free before the route allocated anything (the CUDA context is already counted).
    pub driver_free_at_open: usize,
    pub weights: usize,
    pub context: usize,
    /// Marginal bytes per position for full KV and context-dependent attention workspace.
    pub per_position: usize,
    /// Score rows budgeted at full context and actual shared score/segment allocation.
    pub attention_score_rows: usize,
    pub attention_workspace_bytes: usize,
    pub kv_full: usize,
    pub full_kv_format: &'static str,
    pub window_kv_format: &'static str,
    pub kv_rings: usize,
    /// Primary capacity and combined K+V bytes per row of each compact sliding ring.
    pub compact_window_planes: Vec<(usize, usize)>,
    /// Both buffers of every conv history.
    pub conv: usize,
    /// Activations of one chunk and the head.
    pub work: usize,
    /// The declared expert program's buffers.
    pub declared_work: usize,
    pub driver_free_before_kv: usize,
    pub driver_free_after_load: usize,
    /// Positions the driver's free memory before the full caches holds at this chunk.
    pub max_context: usize,
}

impl MemoryAccount {
    /// Request-local KV and convolution storage. The attention workspace stays shared.
    pub fn session_state_bytes(&self, context: usize) -> Result<usize, String> {
        if context == 0 || context > self.context {
            return Err(format!(
                "session context {context} is outside 1..={}",
                self.context
            ));
        }
        let rings = if self.compact_window_planes.is_empty() {
            self.kv_rings
        } else {
            self.compact_window_planes
                .iter()
                .try_fold(0usize, |sum, &(rows, width)| {
                    rows.min(context).checked_mul(width)?.checked_add(sum)
                })
                .ok_or("session window KV byte size overflow")?
        };
        (self.kv_full / self.context)
            .checked_mul(context)
            .and_then(|bytes| bytes.checked_add(rings))
            .and_then(|bytes| bytes.checked_add(self.conv))
            .ok_or_else(|| "session state byte size overflow".into())
    }

    pub fn describe(&self) -> String {
        let g = |b: usize| b as f64 / (1u64 << 30) as f64;
        format!(
            "memory: device {:.3} GiB, driver free at open {:.3}, weights {:.3}, full KV {:.3}, context {} positions x {} B, rings {:.3}, conv {:.3}, work {:.3}, declared work {:.3}, driver free before KV {:.3} and after load {:.3}, max context {}",
            g(self.device_total),
            g(self.driver_free_at_open),
            g(self.weights),
            g(self.kv_full),
            self.context,
            self.per_position,
            g(self.kv_rings),
            g(self.conv),
            g(self.work),
            g(self.declared_work),
            g(self.driver_free_before_kv),
            g(self.driver_free_after_load),
            self.max_context
        )
    }
}

fn window_capacity(
    window: u32,
    chunk: usize,
    context: usize,
    compact: bool,
) -> Result<usize, String> {
    let span = (window as usize)
        .checked_sub(1)
        .and_then(|prior| prior.checked_add(chunk))
        .ok_or("sliding KV span overflow")?;
    if compact {
        Ok(span.min(context))
    } else {
        span.checked_next_power_of_two()
            .ok_or_else(|| "sliding KV capacity overflow".into())
    }
}

#[test]
fn compact_window_preserves_every_key_across_bulk_writes_and_rewinds() {
    for window in [1, 3, 8, 11] {
        for chunk in [1, 2, 4, 7, 16] {
            for context in [2, 7, 15, 33, 65] {
                let cap = window_capacity(window, chunk, context, true).unwrap();
                for pos in 0..context {
                    for n in 1..=chunk.min(context - pos) {
                        let oldest = pos.saturating_sub(window as usize - 1);
                        let mut ring = vec![usize::MAX; cap];
                        for t in oldest..pos + n {
                            ring[t % cap] = t;
                        }
                        for row in pos..pos + n {
                            for past in row.saturating_sub(window as usize - 1)..=row {
                                assert_eq!(ring[past % cap], past);
                            }
                        }
                        // Rejecting the entire speculative span leaves the prior window intact.
                        assert!((oldest..pos).all(|t| ring[t % cap] == t));
                    }
                }
            }
        }
    }
    assert_eq!(window_capacity(1024, 32, 262144, true).unwrap(), 1055);
    assert_eq!(window_capacity(1024, 32, 262144, false).unwrap(), 2048);
    assert!(window_capacity(2, usize::MAX, 1, true).is_err());
}

#[test]
fn session_state_sizes_exclude_shared_workspace() {
    let account = MemoryAccount {
        context: 256,
        kv_full: 8192,
        kv_rings: 512,
        conv: 128,
        per_position: 96,
        work: 123456,
        ..Default::default()
    };
    assert_eq!(account.session_state_bytes(256).unwrap(), 8832);
    assert_eq!(account.session_state_bytes(8).unwrap(), 896);
    assert!(account.session_state_bytes(0).is_err());
    assert!(account.session_state_bytes(257).is_err());
    let compact = MemoryAccount {
        compact_window_planes: vec![(96, 4), (64, 2)],
        ..account.clone()
    };
    assert_eq!(compact.session_state_bytes(256).unwrap(), 8832);
    assert_eq!(compact.session_state_bytes(8).unwrap(), 432);
    let overflow = MemoryAccount {
        conv: usize::MAX,
        ..account
    };
    assert!(overflow.session_state_bytes(1).is_err());
}

/// Rows of logits one head launch holds.
const HEAD_ROWS: usize = 32;

fn dedicated_logit_words(
    chunk: usize,
    vocab: usize,
    projection_words: usize,
) -> Result<usize, String> {
    let batch_words = HEAD_ROWS
        .min(chunk)
        .checked_mul(vocab)
        .ok_or("logit workspace overflow")?;
    // The projection workspace is idle after the final norm. Keep a persistent row
    // for last_logits across no-head calls, including on routes that capture decode.
    Ok(if batch_words <= projection_words {
        vocab
    } else {
        batch_words
    })
}

pub struct Route<'a> {
    pub dev: Dev,
    plan: ModelPlan,
    visits: Vec<memra_gguf::model_plan::LoopSlotPlan>,
    layers: Vec<LayerW<'a>>,
    slots: Vec<SlotState>,
    sessions: Vec<Option<SavedRequest>>,
    active_session: usize,
    borrowed_decode_tiers: Vec<exl3::DecodeTier>,
    prefix_commit: bool,
    verify_prefixes: Option<VerifyPrefixes>,
    /// Multi-row spans for the next joint decode: (session, tokens), every row returned
    /// (teacher-forced scoring of a given stream on the decode path).
    pub span_rows: Option<Vec<(usize, Vec<u32>)>>,
    /// Cache-aware routing for ordinary decode: (bonus in effect, original biases).
    residency_bias: (f32, Vec<Option<Vec<f32>>>),
    embed: DenseBf16,
    embed_norm: CudaSlice<f32>,
    unembed: Matrix,
    out_norm: CudaSlice<f32>,
    out_query: CudaSlice<f32>,
    w: Work,
    /// Rows one call may hold.
    pub chunk: usize,
    /// Position limit of the active session. `account.context` is the maximum at load.
    pub context: usize,
    pub position: u64,
    /// Which conv-history buffer of every slot is committed (`SlotState::conv`).
    parity: usize,
    red: RedArms,
    /// Fault injection of the atomicity gate: the next forward fails after this slot ran.
    pub fail_after_slot: Option<u32>,
    /// The decode step as a CUDA graph, one per conv-history parity (the step reads the history
    /// of one parity and writes the other), captured after one eager step at that parity. A graph
    /// reads its position and token from the device, so it replays at every position.
    graphs: [Option<CudaGraph>; 2],
    warm: [bool; 2],
    /// Decode steps served by a graph replay since the last counter reset.
    pub graph_steps: Cell<u64>,
    /// A check seam: every step runs eager (the graph's bits are checked against it).
    pub graph_off: bool,
    /// A paged expert bank changes CUDA pointers on a miss and cannot share a captured graph.
    has_paged_experts: bool,
    resident_picks_per_row: u64,
    resident_picks: u64,
    softcap: f64,
    keep: usize,
    hidden: usize,
    /// Bytes of resident weights.
    pub weight_bytes: usize,
    /// Where the card's memory went at load.
    pub account: MemoryAccount,
}

fn program(plan: &ModelPlan) -> Result<&Inkling2Plan, String> {
    plan.inkling2
        .as_ref()
        .ok_or_else(|| "the inkling2 GPU route needs an inkling2 plan".to_string())
}

fn attention_of(layer: &LayerPlan) -> Result<&RelativeBiasAttentionPlan, String> {
    match &layer.attention {
        AttentionPlan::RelativeBias(a) => Ok(a),
        _ => Err(format!("slot {}: not relative-bias attention", layer.index)),
    }
}

fn residual_of(layer: &LayerPlan) -> Result<&BlockAttentionPlan, String> {
    match &layer.residual {
        ResidualTopology::BlockAttention(r) => Ok(r),
        _ => Err(format!(
            "slot {}: not a block attention residual",
            layer.index
        )),
    }
}

fn moe_of(layer: &LayerPlan) -> Result<&MoeMlpPlan, String> {
    match &layer.mlp {
        MlpPlan::Moe(m) => Ok(m),
        _ => Err(format!("slot {}: not an MoE layer", layer.index)),
    }
}

fn rms(norm: &NormPlan) -> Result<f64, String> {
    if norm.kind != NormKind::Rms || norm.weight_transform != WeightTransform::Identity {
        return Err("a norm other than plain RMS".into());
    }
    Ok(decimal(norm.epsilon))
}

/// Refuse every plan shape the route does not implement, before any upload.
fn check_plan(plan: &ModelPlan) -> Result<(), String> {
    let program = program(plan)?;
    if plan.embedding_scale != 1.0 || program.vision_executed || program.output_queries != 1 {
        return Err(
            "a scaled embedding, an executed vision tower or several output queries".into(),
        );
    }
    rms(&program.embedding_norm)?;
    rms(&plan.output_norm)?;
    if let Some(lp) = &program.loop_plan {
        if lp.targets
            != [
                LoopMessageTarget::Query,
                LoopMessageTarget::Key,
                LoopMessageTarget::Value,
                LoopMessageTarget::Mlp,
            ]
        {
            return Err("a loop message order other than q, k, v, mlp".into());
        }
        if lp.gate_rank == 0 || lp.gate_rank > 128 {
            return Err("a controller rank outside 1..=128".into());
        }
    }
    for layer in &plan.layers {
        let at = layer.index;
        let a = attention_of(layer)?;
        let r = residual_of(layer)?;
        let m = moe_of(layer)?;
        rms(&layer.pre_attention_norm)?;
        rms(&layer.pre_mlp_norm)?;
        if a.value_norm != ValueNorm::WeightlessRms || a.key_clip.scale != ClipScale::None {
            return Err(format!(
                "slot {at}: a value norm or key clip the route does not run"
            ));
        }
        if !a.query_heads.is_multiple_of(a.kv_heads) || a.head_dim > 256 || a.relative.rank > 256 {
            return Err(format!("slot {at}: head geometry outside the kernels"));
        }
        if a.relative.extent == 0 || a.relative.extent > 1024 {
            return Err(format!("slot {at}: a bias table wider than 1024"));
        }
        if a.key_conv != a.value_conv
            || a.output_conv.taps != ShortConvTaps::Static
            || program.mlp_output_conv.taps != ShortConvTaps::Static
        {
            return Err(format!(
                "slot {at}: a short convolution layout the route does not run"
            ));
        }
        for conv in [&a.key_conv, &a.output_conv, &program.mlp_output_conv] {
            if conv.kernel < 2 || conv.kernel > 8 {
                return Err(format!(
                    "slot {at}: a short convolution of {} taps",
                    conv.kernel
                ));
            }
        }
        if !r.normalize_values {
            return Err(format!("slot {at}: a depth mix over unnormalized states"));
        }
        match (a.inputs, r.attention_queries) {
            (_, 0) | (AttentionInputs::SharedNorm, 1) | (AttentionInputs::SeparateQkvNorms, 3) => {}
            _ => {
                return Err(format!(
                    "slot {at}: residual queries do not match the inputs"
                ));
            }
        }
        if m.shared.is_some() {
            return Err(format!("slot {at}: a shared expert"));
        }
        if !matches!(
            m.router,
            RouterPlan::Sigmoid {
                normalize_selected: true,
                ..
            }
        ) || !matches!(m.activation, ActivationPlan::SwiGluSoftcapped { .. })
        {
            return Err(format!(
                "slot {at}: a router or activation the route does not run"
            ));
        }
        if m.experts_per_token == 0 || m.experts_per_token > 64 || m.expert_count > 1024 {
            return Err(format!("slot {at}: expert counts outside the kernels"));
        }
    }
    for transform in &plan.logits {
        if !matches!(
            transform,
            LogitsTransform::Softcap(_) | LogitsTransform::Truncate(_)
        ) {
            return Err("a logits transform other than softcap and truncation".into());
        }
    }
    Ok(())
}

const LLM: &str = "model.llm.";
const UNEMBED: &str = "model.llm.unembed.weight";

impl<'a> Route<'a> {
    /// Uploads the text weights as stored and allocates the state of every slot.
    /// `context`: positions a request may reach; `chunk`: rows one call may hold.
    pub fn load(
        dev: Dev,
        ck: &Ckpt,
        plan: &ModelPlan,
        context: usize,
        chunk: usize,
    ) -> Result<Self, String> {
        if ck.plan != *plan {
            return Err("the checkpoint's tensor contract was bound for another plan".into());
        }
        Self::load_weights(dev, Source::Original(ck), plan, context, chunk, None)
    }

    /// Load the EXL3 text candidate with its declared expert codebook. Its expert cache pages selected matrices from the bound safetensors.
    pub fn load_exl3(
        dev: Dev,
        weights: &'a memra_gguf::model_packs::inkling2::exl3::Exl3TextWeights<'a>,
        context: usize,
        chunk: usize,
        expert_cache_bytes: usize,
    ) -> Result<Self, String> {
        Self::load_exl3_mapped(dev, weights, context, chunk, expert_cache_bytes, None)
    }

    /// Supplying the source model lets fully resident expert layers upload adjacent
    /// checkpoint spans together when bulk preloading is enabled.
    pub fn load_exl3_mapped(
        dev: Dev,
        weights: &'a memra_gguf::model_packs::inkling2::exl3::Exl3TextWeights<'a>,
        context: usize,
        chunk: usize,
        expert_cache_bytes: usize,
        model: Option<&StModel>,
    ) -> Result<Self, String> {
        let bulk = std::env::var("MEMRA_INKLING_EXL3_BULK_PRELOAD").as_deref() == Ok("1");
        let priorities =
            Exl3HostPriorities::configured(weights, dev.exl3_options.max_host_ranks())?;
        let mut route = Self::load_weights(
            dev,
            Source::exl3(weights, expert_cache_bytes)?,
            &weights.text_plan,
            context,
            chunk,
            model.filter(|_| bulk),
        )?;
        #[cfg(feature = "inkling-host-experts")]
        {
            route.dev.registered_pages =
                registered_wave::Pages::configured(model, weights, &route.layers)?;
            route.dev.sync()?;
            pinned_sources::release_file_pages();
            if let Some(pin) = pinned_sources::configured(route.dev.st.context(), weights)? {
                eprintln!(
                    "pinned expert sources: tmpfs={:.2} GB file={:.2} GB experts={} regions={} unpinned={} ({:.2} GB) in {:.1}s",
                    pin.tmpfs_bytes as f64 / 1e9,
                    pin.file_bytes as f64 / 1e9,
                    pin.experts,
                    pin.regions,
                    pin.unpinned_experts,
                    pin.unpinned_bytes as f64 / 1e9,
                    pin.seconds
                );
            }
            if std::env::var("MEMRA_INKLING_ZERO_COPY_DECODE").as_deref() == Ok("1") {
                let mut in_host = 0;
                for layer in &mut route.layers {
                    if let LayerExperts::Paged(cache) = &mut layer.experts {
                        in_host += cache.install_zero_copy_table(&route.dev)?;
                    }
                }
                eprintln!(
                    "zero-copy decode table: {in_host} experts read in place from pinned host memory"
                );
            }
        }
        if let Some(priorities) = priorities {
            for (layer, scores) in route
                .layers
                .iter_mut()
                .zip(priorities.expected_upload_bytes)
            {
                let LayerExperts::Paged(cache) = &mut layer.experts else {
                    return Err("EXL3 host priorities require packed experts".into());
                };
                cache.set_host_priority(scores);
            }
            route.dev.host_expert_priority_sha256 = Some(priorities.file_sha256);
        }
        Ok(route)
    }
    fn load_weights(
        mut dev: Dev,
        ck: Source<'a, '_>,
        plan: &ModelPlan,
        context: usize,
        chunk: usize,
        model: Option<&StModel>,
    ) -> Result<Self, String> {
        if context == 0 || chunk == 0 || chunk > 65535 {
            return Err("Inkling requires a nonempty context and 1..65535 rows per chunk".into());
        }
        check_plan(plan)?;
        // Eligible dense EXL3 matrices retain their stored F16 weights on the device.
        dev.exl3_plain_f16 = std::env::var_os("MEMRA_INKLING_EXL3_PLAIN_F16")
            .map_or(matches!(ck, Source::Exl3(..)), |value| value == "1");
        dev.exl3_bf16_blocks = matches!(ck, Source::Exl3(..))
            && std::env::var_os("MEMRA_INKLING_EXL3_BF16_BLOCKS").is_some_and(|value| value == "1");
        let full_kv_format = KvLayout::configured("MEMRA_INKLING_FULL_KV")?;
        let window_kv_format = KvLayout::configured("MEMRA_INKLING_WINDOW_KV")?;
        dev.bind()?;
        let (free_at_open, device_total) = dev.driver_free()?;
        let program = program(plan)?;
        let visits = program.visits(&plan.layers)?;
        let hidden = plan.hidden_size as usize;
        let vocab = plan.vocab_size as usize;
        let physical = program.numerics.experts.len();
        let declared = program
            .numerics
            .experts
            .iter()
            .any(|e| e.activation == ExpertActivationMode::Declared);
        if declared && unsafe { ffi::memra_ink2_actq_built() } != 1 {
            return Err(
                "the plan runs the declared act-quant experts and this build has no block-scaled target"
                    .into(),
            );
        }
        if declared
            && (!program.numerics.gate_up_interleaved
                || !program.numerics.routed_weight_before_down)
        {
            return Err(
                "the declared expert program needs interleaved gate/up and the routing weight before down"
                    .into(),
            );
        }
        if !program.numerics.gate_up_interleaved {
            return Err("gate/up rows that are not interleaved".into());
        }
        let mut softcap = 0.0;
        let mut keep = vocab;
        for transform in &plan.logits {
            match transform {
                LogitsTransform::Softcap(cap) => softcap = decimal(*cap),
                LogitsTransform::Truncate(rows) => keep = keep.min(*rows as usize),
                _ => {}
            }
        }
        let core = program
            .loop_plan
            .as_ref()
            .map_or(0, |lp| (lp.core_end - lp.core_start) as usize);
        let cross = if core > 0 {
            Some((
                ck.f32s(
                    &format!("{LLM}middle_cycle_cross_pass_queries"),
                    &[2 * core, hidden],
                )?,
                ck.f32s(
                    &format!("{LLM}middle_cycle_cross_pass_kv_queries"),
                    &[2 * core, hidden],
                )?,
            ))
        } else {
            None
        };
        let mut layers = Vec::with_capacity(physical);
        for p in 0..physical as u32 {
            let slots: Vec<&memra_gguf::model_plan::LoopSlotPlan> =
                visits.iter().filter(|s| s.physical_layer == p).collect();
            let first = slots
                .first()
                .ok_or_else(|| format!("physical layer {p} has no slot"))?;
            let layer = &plan.layers[first.slot as usize];
            let a = attention_of(layer)?;
            let r = residual_of(layer)?;
            let m = moe_of(layer)?;
            let numerics = &program.numerics.experts[p as usize];
            let (heads, kvh, dim, rank, extent) = (
                a.query_heads as usize,
                a.kv_heads as usize,
                a.head_dim as usize,
                a.relative.rank as usize,
                a.relative.extent as usize,
            );
            let (qw, kvw) = (heads * dim, kvh * dim);
            let prefix = format!("{LLM}layers.{p}.");
            let norms = match a.inputs {
                AttentionInputs::SharedNorm => {
                    vec![ck.f32_dev(&dev, &format!("{prefix}attn_norm.weight"), &[hidden])?]
                }
                AttentionInputs::SeparateQkvNorms => vec![
                    ck.f32_dev(&dev, &format!("{prefix}q_input_norm.weight"), &[hidden])?,
                    ck.f32_dev(&dev, &format!("{prefix}k_input_norm.weight"), &[hidden])?,
                    ck.f32_dev(&dev, &format!("{prefix}v_input_norm.weight"), &[hidden])?,
                ],
            };
            let attn_queries = match r.attention_queries {
                0 => None,
                count => {
                    let index = p
                        .checked_sub(1)
                        .ok_or("the first layer has no attention mix")?;
                    let name = format!("{LLM}attn_res.attn_queries.{index}");
                    let count = count as usize;
                    let values = if count == 1 {
                        ck.f32s(&name, &[hidden])?
                    } else {
                        ck.f32s(&name, &[count, hidden])?
                    };
                    Some((dev.up(&values)?, count))
                }
            };
            let conv = |name: &str,
                        plan_conv: &memra_gguf::model_plan::ShortConvPlan|
             -> Result<ConvW, String> {
                let (channels, kernel) = (plan_conv.channels as usize, plan_conv.kernel as usize);
                Ok(match plan_conv.taps {
                    ShortConvTaps::Static => ConvW {
                        taps: ck.f32_dev(
                            &dev,
                            &format!("{prefix}{name}.weight"),
                            &[channels, 1, kernel],
                        )?,
                        dynamic: None,
                        kernel,
                        channels,
                    },
                    ShortConvTaps::StaticPlusDynamic { groups } => ConvW {
                        taps: ck.f32_dev(
                            &dev,
                            &format!("{prefix}{name}.static_w"),
                            &[kernel, channels],
                        )?,
                        dynamic: Some((
                            ck.matrix(
                                &dev,
                                &format!("{prefix}{name}.weight_proj"),
                                &[kernel * groups as usize, hidden],
                            )?,
                            groups as usize,
                        )),
                        kernel,
                        channels,
                    },
                })
            };
            let scale = |name: &str,
                         kind: ClipScale,
                         width: usize|
             -> Result<Option<CudaSlice<f32>>, String> {
                Ok(match kind {
                    ClipScale::PerHeadChannel => Some(ck.f32_dev(
                        &dev,
                        &format!("{prefix}attn.{name}.scale"),
                        &[heads, width],
                    )?),
                    ClipScale::None => None,
                })
            };
            let experts = m.expert_count as usize;
            let width = m.expert_intermediate_size as usize;
            let selection_bias = matches!(
                m.router,
                RouterPlan::Sigmoid {
                    selection_bias: true,
                    ..
                }
            );
            let ctrl = if slots.iter().any(|s| s.message) {
                let lp = program.loop_plan.as_ref().ok_or("message outside a loop")?;
                let (query_mlp, key_value) =
                    cross.as_ref().ok_or("a message slot outside a loop")?;
                let index = p
                    .checked_sub(lp.core_start)
                    .filter(|i| (*i as usize) < core)
                    .ok_or("a message slot is a core layer")? as usize;
                let queries = memra_reference::inkling2::ops::message_queries(
                    query_mlp, key_value, index, hidden,
                );
                let rank = lp.gate_rank as usize;
                let mut ctrls = Vec::with_capacity(4);
                for target in ["attn", "k", "v", "mlp"] {
                    let cp = format!("{prefix}controllers.{target}.");
                    ctrls.push(CtrlW {
                        down: ck.bf16(&dev, &format!("{cp}down_weight"), &[rank, 2 * hidden])?,
                        forget: ck.bf16(&dev, &format!("{cp}forget_weight"), &[hidden, rank])?,
                        gain: ck.bf16(&dev, &format!("{cp}gain_weight"), &[hidden, rank])?,
                    });
                }
                Some((ctrls, dev.up(&queries)?))
            } else {
                None
            };
            layers.push(LayerW {
                norms,
                attn_queries,
                wq: ck.matrix(&dev, &format!("{prefix}attn.wq_du.weight"), &[qw, hidden])?,
                wr: ck.matrix(
                    &dev,
                    &format!("{prefix}attn.wr_du.weight"),
                    &[heads * rank, hidden],
                )?,
                sink: ck.matrix(
                    &dev,
                    &format!("{prefix}attn.attn_sink_proj.weight"),
                    &[heads, hidden],
                )?,
                gate: ck.matrix(
                    &dev,
                    &format!("{prefix}attn.gate_attn.weight"),
                    &[qw, hidden],
                )?,
                wk: ck.matrix(&dev, &format!("{prefix}attn.wk_dv.weight"), &[kvw, hidden])?,
                wv: ck.matrix(&dev, &format!("{prefix}attn.wv_dv.weight"), &[kvw, hidden])?,
                wo: ck.matrix(&dev, &format!("{prefix}attn.wo_ud.weight"), &[hidden, qw])?,
                q_scale: scale("q_l2_clip", a.query_clip.scale, dim)?,
                r_scale: scale("rel_l2_clip", a.relative.clip.scale, rank)?,
                table: ck.f32_dev(
                    &dev,
                    &format!("{prefix}attn.rel_logits_proj.proj"),
                    &[rank, extent],
                )?,
                kconv: conv("attn.k_sconv", &a.key_conv)?,
                vconv: conv("attn.v_sconv", &a.value_conv)?,
                oconv: conv("attn_sconv", &a.output_conv)?,
                mconv: conv("mlp_sconv", &program.mlp_output_conv)?,
                mlp_query: ck.f32_dev(
                    &dev,
                    &format!("{LLM}attn_res.mlp_queries.{p}"),
                    &[hidden],
                )?,
                mlp_norm: ck.f32_dev(&dev, &format!("{prefix}mlp_norm.weight"), &[hidden])?,
                router_w: ck.matrix(
                    &dev,
                    &format!("{prefix}mlp.gate.weight"),
                    &[experts, hidden],
                )?,
                host_router: ck.host_router(&format!("{prefix}mlp.gate.weight"), experts, hidden),
                router_b: if selection_bias {
                    Some(ck.f32_dev(&dev, &format!("{prefix}mlp.gate.bias"), &[experts])?)
                } else {
                    None
                },
                experts: ck.experts(&dev, p as usize, numerics.weight, experts, width, hidden)?,
                ctrl,
            });
        }
        let embed = ck.embedding(&dev, &format!("{LLM}embed.weight"), &[vocab, hidden])?;
        let embed_norm = ck.f32_dev(&dev, &format!("{LLM}embed_norm.weight"), &[hidden])?;
        let unembed = ck.matrix(&dev, UNEMBED, &[vocab, hidden])?;
        let out_norm = ck.f32_dev(&dev, &format!("{LLM}norm.weight"), &[hidden])?;
        let out_query = ck.f32_dev(&dev, &format!("{LLM}attn_res.output_query"), &[hidden])?;
        let weight_bytes = dev.allocated.get();
        let mut account = MemoryAccount {
            device_total,
            driver_free_at_open: free_at_open,
            full_kv_format: full_kv_format.name(),
            window_kv_format: window_kv_format.name(),
            weights: weight_bytes,
            context,
            ..MemoryAccount::default()
        };

        // state (the full-attention caches, the only part that grows with the context, are
        // allocated last, after the admission check)
        let mut full_kv: Vec<(usize, [usize; 2])> = Vec::new();
        let mut slots = Vec::with_capacity(plan.layers.len());
        let (
            mut max_q,
            mut max_kv,
            mut max_r,
            mut max_heads,
            mut max_e,
            mut max_k,
            mut max_f,
            mut max_dyn,
        ) = (
            0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 1usize,
        );
        let mut has_striped_geometry = false;
        let mut max_keys = 1usize;
        let mut max_window = 1usize;
        let mut blocks = BTreeMap::new();
        for layer in &plan.layers {
            let a = attention_of(layer)?;
            let m = moe_of(layer)?;
            has_striped_geometry |= a.query_heads == 48
                && a.kv_heads == 8
                && a.head_dim == 128
                && a.relative.rank == 16
                && a.relative.extent == 1024
                && matches!(a.window, None | Some(1024));
            let kvw = (a.kv_heads * a.head_dim) as usize;
            let cap = match a.window {
                // the window of a call's oldest row plus the rows of the call
                Some(window) => window_capacity(
                    window,
                    dev.exl3_options.window_write_chunk(window_kv_format, chunk),
                    context,
                    dev.exl3_options.compact_window_kv,
                )?,
                None => context,
            };
            let history = a.key_conv.kernel as usize - 1;
            max_window = max_window.max(a.window.unwrap_or(0) as usize);
            max_keys = max_keys.max(a.window.map_or(context, |w| w as usize));
            let kv_format = if a.window.is_some() {
                window_kv_format
            } else {
                full_kv_format
            };
            let row_bytes = kv_format.sizes(kvw, 1)?;
            let pair_stride = row_bytes[0]
                .checked_add(row_bytes[1])
                .ok_or("KV row size overflow")?;
            let plane_bytes = kv_format.sizes(kvw, cap)?;
            let [initial_key, initial_value] = if a.window.is_some() {
                account.kv_rings += plane_bytes[0]
                    .checked_add(plane_bytes[1])
                    .ok_or("KV ring size overflow")?;
                if dev.exl3_options.compact_window_kv {
                    account.compact_window_planes.push((cap, pair_stride));
                }
                plane_bytes
            } else {
                full_kv.push((slots.len(), plane_bytes));
                account.per_position += pair_stride;
                row_bytes
            };
            let slot = SlotState {
                kc: dev.zeros(initial_key)?.into(),
                vc: dev.zeros(initial_value)?.into(),
                kv_format,
                cap,
                conv: [
                    [dev.zeros(history * kvw)?, dev.zeros(history * kvw)?],
                    [dev.zeros(history * kvw)?, dev.zeros(history * kvw)?],
                    [
                        dev.zeros((a.output_conv.kernel as usize - 1) * hidden)?,
                        dev.zeros((a.output_conv.kernel as usize - 1) * hidden)?,
                    ],
                    [
                        dev.zeros((program.mlp_output_conv.kernel as usize - 1) * hidden)?,
                        dev.zeros((program.mlp_output_conv.kernel as usize - 1) * hidden)?,
                    ],
                ],
            };
            account.conv += slot.convolution_bytes();
            slots.push(slot);
            max_q = max_q.max((a.query_heads * a.head_dim) as usize);
            max_kv = max_kv.max(kvw);
            max_r = max_r.max((a.query_heads * a.relative.rank) as usize);
            max_heads = max_heads.max(a.query_heads as usize);
            max_e = max_e.max(m.expert_count as usize);
            max_k = max_k.max(m.experts_per_token as usize);
            max_f = max_f.max(m.expert_intermediate_size as usize);
            if let ShortConvTaps::StaticPlusDynamic { groups } = a.key_conv.taps {
                max_dyn = max_dyn.max((groups * a.key_conv.kernel) as usize);
            }
            if residual_of(layer)?.starts_block {
                blocks.insert(layer.index, dev.zeros(chunk * hidden)?);
            }
        }
        let stripe_prefill = dev.exl3_options.striped_prefill
            && chunk >= 16
            && max_keys >= 1024
            && has_striped_geometry;
        // Packed global attention stripes any prefill to fit this shared allocation.
        // Keep the full 16-row float path's allocation when it was explicitly enabled.
        let score_rows = if stripe_prefill {
            16
        } else if !full_kv.is_empty() && full_kv_format.packed_bits().is_some() {
            dev.exl3_options.packed_score_rows.min(chunk)
        } else {
            1
        };
        account.attention_score_rows = score_rows;
        let full_kv_per_position = account.per_position;
        let value_chunk = dev.exl3_options.attention_value_chunk;
        let pairs = chunk * max_k;
        let expert_work_pairs = if ck.packed() {
            exl3::pair_capacity(pairs, max_k, dev.exl3_options.expert_pair_tile)
        } else {
            pairs
        };
        let expert_mix_tail = if ck.packed() && dev.exl3_options.share_expert_mix_tail {
            let rotation_rows = if dev.exl3_decode_gate_up {
                expert_work_pairs.max(max_k.checked_mul(2).ok_or("EXL3 decode scratch overflow")?)
            } else {
                expert_work_pairs
            };
            exl3::ExpertMixTail::new(chunk, hidden, max_f, expert_work_pairs, rotation_rows)
        } else {
            None
        };
        let separate_pairs = if expert_mix_tail.is_some() {
            0
        } else {
            expert_work_pairs
        };
        let tile_words = if ck.packed() {
            1 // EXL3 waves carry only an original pair index per row.
        } else {
            unsafe { ffi::memra_ink2g_tile_words() as usize }
        };
        let rh = chunk * hidden;
        let loop_rows = if visits.iter().any(|v| v.pass.is_some()) {
            rh
        } else {
            0
        };
        let message_rows = if visits.iter().any(|v| v.message) {
            rh
        } else {
            0
        };
        let before_work = dev.allocated.get();
        let dq = DeclaredWork::alloc(&dev, if declared { pairs } else { 0 }, hidden, max_f)?;
        account.declared_work = dev.allocated.get() - before_work;
        let attention_words = attention_workspace_words(
            max_heads,
            max_keys,
            max_q,
            dev.exl3_options.attention_value_chunk,
            score_rows,
        )?;
        // Host-owned pairs can be written after the device waves. Those configurations
        // need all original destinations simultaneously for the existing final reduction.
        let rank_slots = if ck.packed()
            && dev.exl3_options.compact_rank_storage
            && dev.exl3_options.max_host_ranks() == 0
        {
            rank_storage::reserved_slots(chunk, max_k, expert_work_pairs, pairs)
        } else {
            pairs
        };
        let ranked_words = rank_slots
            .checked_mul(hidden)
            .ok_or("expert output workspace overflow")?;
        let projection_layout = ProjectionLayout::new(
            chunk,
            max_q,
            max_r,
            max_heads,
            max_kv,
            max_dyn,
            max_e,
            ranked_words,
        )?
        .with_scores(attention_words)?;
        let logit_words = dedicated_logit_words(chunk, keep, projection_layout.words)?;
        let w = Work {
            exl: if let exl3::Source::Exl3(weights, ..) = &ck {
                Some(exl3::Scratch::new(
                    &dev,
                    weights,
                    chunk,
                    max_f.max(hidden),
                    max_k,
                    expert_work_pairs,
                    ck.shared_upload_bytes(),
                    expert_mix_tail,
                )?)
            } else {
                None
            },
            h: dev.zeros(rh)?,
            prelude: dev.zeros(loop_rows)?,
            bank_h: dev.zeros(loop_rows)?,
            blocks,
            mixed: dev.zeros(3 * rh)?,
            xc: dev.zeros(3 * message_rows)?,
            normalized: dev.zeros(rh)?,
            msg: dev.zeros(4 * message_rows)?,
            projection_work: dev.zeros(projection_layout.words)?,
            projection_layout,
            packed_score_words: attention_words,
            ids: dev.zeros(pairs)?,
            wts: dev.zeros(pairs)?,
            margin: dev.zeros(chunk)?,
            tiles: dev.zeros(pairs * tile_words)?,
            gu: dev.zeros(separate_pairs * 2 * max_f)?,
            act: dev.zeros(separate_pairs * max_f)?,
            dscr: dev.zeros(chunk * 128)?,
            posd: dev.zeros(1)?,
            asc_ld: max_keys,
            logits: dev.zeros(logit_words)?,
            best: dev.zeros(HEAD_ROWS)?,
            tok: dev.zeros(chunk)?,
            dq,
        };
        account.work = dev.allocated.get() - before_work - account.declared_work;
        // ---- admission: the full-attention caches against what the driver has free now
        dev.sync()?;
        let (free_before_kv, _) = dev.driver_free()?;
        account.driver_free_before_kv = free_before_kv;
        let available_kv = free_before_kv
            .checked_sub(ck.budget())
            .ok_or("EXL3 expert cache exceeds free VRAM after trunk and workspace")?;
        let attention_bytes = attention_words
            .checked_mul(size_of::<f64>())
            .ok_or("attention workspace byte size overflow")?;
        account.attention_workspace_bytes = attention_bytes;
        if full_kv_per_position != 0
            && context >= max_window
            && attention_bytes >= projection_layout.score_credit_bytes
        {
            let one_row = max_heads * size_of::<f64>();
            let segmented = if value_chunk == 0 {
                0
            } else {
                (2 * max_q * size_of::<f64>()).div_ceil(value_chunk)
            };
            account.per_position += (score_rows * one_row).max(one_row + segmented);
        }
        let context_budget = available_kv
            .checked_add(attention_bytes.saturating_sub(projection_layout.score_credit_bytes))
            .ok_or("context memory budget overflow")?;
        account.max_context = maximum_attention_context(
            context_budget,
            full_kv_per_position,
            max_window,
            max_heads,
            max_q,
            value_chunk,
            score_rows,
            projection_layout.score_credit_bytes,
        );
        let kv_bytes = context
            .checked_mul(full_kv_per_position)
            .ok_or("full KV byte size overflow")?;
        let page = dev.full_kv_page()?;
        let borrowed_decode_tiers = ck.borrowed_tiers(page)?;
        let kv_reservation =
            full_kv
                .iter()
                .flat_map(|(_, sizes)| sizes)
                .try_fold(0usize, |sum, &bytes| {
                    sum.checked_add(full_plane_reservation(bytes, page)?)
                        .ok_or("full KV reservation overflow".to_string())
                })?;
        if kv_reservation > available_kv {
            return Err(format!(
                "context {context} needs {kv_reservation} bytes of full-attention cache and the driver has {free_before_kv} free; this card holds at most {} positions at chunk {chunk}. {}",
                account.max_context,
                account.describe()
            ));
        }
        for (slot, [key_bytes, value_bytes]) in full_kv {
            slots[slot].kc = dev.kv_plane(key_bytes, page)?;
            slots[slot].vc = dev.kv_plane(value_bytes, page)?;
        }
        account.kv_full = kv_bytes;
        let mut resident_picks_per_row = 0;
        let preload_start = dev.allocated.get();
        if ck.packed() && (dev.exl3_options.resident_routing || ck.sharded()) {
            let full_size = layers
                .iter()
                .map(|layer| match &layer.experts {
                    LayerExperts::Paged(cache) => cache.resident_bytes(),
                    LayerExperts::Original(..) => 0,
                })
                .sum::<usize>();
            for layer in &mut layers {
                if let LayerExperts::Paged(cache) = &mut layer.experts {
                    cache.preload(&dev, full_size <= ck.budget(), model)?;
                }
            }
            for visit in &visits {
                if matches!(&layers[visit.physical_layer as usize].experts, LayerExperts::Paged(cache) if cache.table.is_some())
                {
                    resident_picks_per_row +=
                        u64::from(moe_of(&plan.layers[visit.slot as usize])?.experts_per_token);
                }
            }
        }
        let weight_bytes = weight_bytes + dev.allocated.get() - preload_start;
        account.weights = weight_bytes;
        let has_paged_experts = layers.iter().any(
            |layer| matches!(&layer.experts, LayerExperts::Paged(cache) if cache.table.is_none()),
        );
        dev.sync()?;
        if let Some(m) = model {
            m.advise_dontneed_all();
        }
        account.driver_free_after_load = dev.driver_free()?.0;
        Ok(Self {
            dev,
            plan: plan.clone(),
            visits,
            layers,
            slots,
            sessions: vec![None],
            active_session: 0,
            borrowed_decode_tiers,
            embed,
            embed_norm,
            unembed,
            out_norm,
            out_query,
            w,
            chunk,
            context,
            position: 0,
            parity: 0,
            red: RedArms::default(),
            fail_after_slot: None,
            graphs: [None, None],
            warm: [false, false],
            graph_steps: Cell::new(0),
            graph_off: has_paged_experts,
            prefix_commit: std::env::var("MEMRA_INKLING_VERIFY_PREFIX_COMMIT").as_deref()
                == Ok("1"),
            verify_prefixes: None,
            span_rows: None,
            residency_bias: (0.0, Vec::new()),
            has_paged_experts,
            resident_picks_per_row,
            resident_picks: 0,
            softcap,
            keep,
            hidden,
            weight_bytes,
            account,
        })
    }

    /// Kept vocabulary rows (the padded ids are never computed).
    pub fn vocab(&self) -> usize {
        self.keep
    }

    /// Whether eligible plain F16 matrices use their native storage and matrix kernels.
    pub fn bf16_block_bytes_saved(&self) -> usize {
        self.dev.bf16_block_bytes_saved.get()
    }

    pub fn plain_f16_enabled(&self) -> bool {
        self.dev.exl3_plain_f16
    }

    /// Aggregate hits, misses and host-to-device expert weight bytes across physical layers.
    pub fn exl3_cache_stats(&self) -> (u64, u64, u64) {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.experts {
                LayerExperts::Paged(cache) => Some((cache.hits, cache.misses, cache.copied)),
                LayerExperts::Original(..) => None,
            })
            .fold((self.resident_picks, 0, 0), |(h, m, b), (dh, dm, db)| {
                (h + dh, m + dm, b + db)
            })
    }

    /// Start a cold, single-session cache trial within the memory admitted at model load.
    pub fn reset_exl3_cache_trial(
        &mut self,
        limits: &[usize],
        recycle_evictions: bool,
    ) -> Result<(), String> {
        if self.sessions.len() != 1 || limits.len() != self.layers.len() {
            return Err("cache trial requires one session and one limit per physical layer".into());
        }
        for (index, (layer, &limit)) in self.layers.iter().zip(limits).enumerate() {
            let LayerExperts::Paged(cache) = &layer.experts else {
                return Err("cache trial requires EXL3 experts".into());
            };
            let top = moe_of(&self.plan.layers[index])?.experts_per_token as usize;
            cache.validate_trial_limit(limit, top)?;
        }
        self.dev.sync()?;
        self.reset()?;
        for (layer, &limit) in self.layers.iter_mut().zip(limits) {
            if let LayerExperts::Paged(cache) = &mut layer.experts {
                cache.reset_trial_limit(limit, recycle_evictions);
            }
        }
        Ok(())
    }

    /// EXL3 layers with a complete GPU-addressable table, including all resident expert weights.
    pub fn exl3_resident_layers(&self) -> usize {
        self.layers.iter().filter(|layer| matches!(&layer.experts, LayerExperts::Paged(cache) if cache.table.is_some())).count()
    }
    pub fn exl3_preloaded_decode_experts(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.experts {
                LayerExperts::Paged(cache) => Some(cache.decode_seed_ids().len()),
                LayerExperts::Original(..) => None,
            })
            .sum()
    }
    pub fn exl3_fixed_experts(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| match &layer.experts {
                LayerExperts::Paged(cache) => cache.fixed_experts(),
                LayerExperts::Original(..) => 0,
            })
            .sum()
    }
    pub fn exl3_decode_cache_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match &l.experts {
                LayerExperts::Paged(c) => c.decode_slot_bytes(),
                _ => 0,
            })
            .sum::<usize>()
            + self.borrowed_decode_bytes()
    }
    pub fn borrowed_decode_bytes(&self) -> usize {
        self.w
            .exl
            .as_ref()
            .and_then(|s| s.borrowed_decode.len().checked_sub(1))
            .map_or(0, |i| self.borrowed_decode_tiers[i].cumulative_physical)
    }

    /// Remove every reference to the returned upper slots before releasing their physical storage.
    fn shrink_borrowed_decode(&mut self, tiers: usize) {
        let Some(scratch) = self.w.exl.as_mut() else {
            return;
        };
        if scratch.borrowed_decode.len() <= tiers {
            return;
        }
        for (i, layer) in self.layers.iter_mut().enumerate() {
            if let LayerExperts::Paged(cache) = &mut layer.experts {
                let slots = tiers.checked_sub(1).map_or(cache.base_decode_slots(), |k| {
                    self.borrowed_decode_tiers[k].counts[i]
                });
                cache.resize_decode_slots(slots, 0, 0);
            }
        }
        // Fully mapped VMM owners synchronize their stream and return physical pages to the driver.
        scratch.borrowed_decode.truncate(tiers);
    }

    fn prepare_borrowed_decode(
        &mut self,
        spans: &[SessionSpan],
        use_cache: bool,
    ) -> Result<(), String> {
        if self.borrowed_decode_tiers.is_empty() {
            return Ok(());
        }
        // By default only session zero lends memory. MEMRA_INKLING_LEND_ALL_SESSIONS=1 sums the
        // unused on-demand KV of every session; the tiers shrink before any session's KV grows.
        static LEND_ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let lend_all = *LEND_ALL
            .get_or_init(|| std::env::var("MEMRA_INKLING_LEND_ALL_SESSIONS").as_deref() == Ok("1"));
        let lenders = if lend_all {
            self.sessions.len().max(1)
        } else {
            1
        };
        let mut spare = 0usize;
        for lender in 0..lenders {
            let (states, current) = self
                .sessions
                .get(lender)
                .and_then(Option::as_ref)
                .map_or((&self.slots, self.position), |s| (&s.slots, s.position));
            if lend_all
                && self.sessions.get(lender).is_some_and(Option::is_none)
                && lender != self.active_session
            {
                continue;
            }
            let end = spans
                .iter()
                .find(|s| s.saved.unwrap_or(self.active_session) == lender)
                .map_or(Some(current as usize), |s| {
                    (s.position as usize).checked_add(s.rows)
                })
                .ok_or("KV position overflow")?;
            for state in states {
                if !state.kc.is_on_demand() {
                    continue;
                }
                for plane in [&state.kc, &state.vc] {
                    let extent = end
                        .checked_mul(plane.len() / state.cap)
                        .ok_or("KV extent overflow")?;
                    let page = plane.granularity().expect("on-demand KV granularity");
                    spare = spare
                        .checked_add(lendable_kv_bytes(
                            plane.reserved_bytes(),
                            plane.physical_bytes(),
                            extent,
                            page,
                        ))
                        .ok_or("lendable KV sum overflow")?;
                }
            }
        }
        let permitted = self
            .borrowed_decode_tiers
            .partition_point(|t| t.cumulative_physical <= spare);
        self.shrink_borrowed_decode(permitted);
        if !use_cache {
            return Ok(());
        }
        let scratch = self
            .w
            .exl
            .as_mut()
            .expect("borrowed slots require EXL3 weights");
        for index in scratch.borrowed_decode.len()..permitted {
            let tier = &self.borrowed_decode_tiers[index];
            // Publish one complete shared tier only after every byte backing its slots is available.
            let buffer = match KvPlane::vmm(self.dev.st.clone(), tier.payload) {
                Ok(buffer) => buffer,
                Err(e) => {
                    self.dev.sync()?;
                    eprintln!(
                        "limiting borrowed decode cache to {index} tiers after allocation failed: {e}"
                    );
                    self.borrowed_decode_tiers.truncate(index);
                    break;
                }
            };
            let before = index
                .checked_sub(1)
                .map_or(0, |i| self.borrowed_decode_tiers[i].cumulative_physical);
            if buffer.physical_bytes() != tier.cumulative_physical - before {
                return Err("borrowed decode cache VMM page geometry changed".into());
            }
            scratch.borrowed_decode.push(buffer);
            for (i, layer) in self.layers.iter_mut().enumerate() {
                if let LayerExperts::Paged(cache) = &mut layer.experts {
                    cache.resize_decode_slots(tier.counts[i], index, tier.offsets[i]);
                }
            }
        }
        Ok(())
    }
    pub fn configure_decode_slots(&mut self, enabled: bool, cold: bool) {
        self.dev.exl3_decode_slots_for_request = enabled;
        if cold {
            for layer in &mut self.layers {
                if let LayerExperts::Paged(c) = &mut layer.experts {
                    c.clear_decode_slots();
                }
            }
        }
    }
    pub fn exl3_shared_upload_bytes(&self) -> usize {
        self.w
            .exl
            .as_ref()
            .and_then(|s| s.shared_upload.as_ref())
            .map_or(0, CudaSlice::len)
    }
    pub fn normalization_workspace_bytes(&self) -> usize {
        self.w.normalized.len() * size_of::<f32>()
    }
    pub fn projection_workspace_bytes(&self) -> usize {
        self.w.projection_work.len() * size_of::<f32>()
    }
    pub fn exl3_rotation_bytes(&self) -> [usize; 2] {
        self.w
            .exl
            .as_ref()
            .map_or([0; 2], exl3::Scratch::rotation_bytes)
    }
    pub fn exl3_uses_mix_tail(&self) -> bool {
        self.w
            .exl
            .as_ref()
            .is_some_and(exl3::Scratch::uses_mix_tail)
    }
    pub fn set_host_prefill_expert_batches(&mut self, enabled: bool) -> Result<(), String> {
        if enabled
            && (self.dev.host_prefill_max_uses.unwrap_or(0) == 0
                || self.dev.exl3_options.host_batch_width == 0)
        {
            return Err("host_prefill_expert_batches needs a positive host_prefill_max_uses and host batch width".into());
        }
        self.dev.host_prefill_expert_batches = enabled;
        Ok(())
    }

    pub fn set_host_prefill_max_uses(&mut self, uses: Option<usize>) -> Result<(), String> {
        if uses.is_some_and(|value| value > 0) {
            if !self.dev.exl3_expert_major_for_request {
                return Err("host_prefill_max_uses requires expert-major prefill".into());
            }
            if self.dev.exl3_options.host_expert_ranks == 0 {
                return Err("host_prefill_max_uses needs a configured CPU expert rank".into());
            }
        }
        self.dev.host_prefill_max_uses = uses;
        self.dev.host_prefill_cpu_bytes_per_pair = None;
        self.dev.host_prefill_visit_profile = None;
        self.dev.host_prefill_overlap = None;
        Ok(())
    }

    /// Calibrate whole-expert prompt assignments in bytes of DMA per CPU token/expert pair.
    pub fn set_host_prefill_cpu_bytes_per_pair(
        &mut self,
        cost: Option<std::num::NonZeroU64>,
    ) -> Result<(), String> {
        if cost.is_some() && self.dev.host_prefill_max_uses.unwrap_or(0) == 0 {
            return Err(
                "host_prefill_cpu_bytes_per_pair requires positive host_prefill_max_uses".into(),
            );
        }
        self.dev.host_prefill_cpu_bytes_per_pair = cost;
        Ok(())
    }

    pub fn set_host_prefill_visit_profile(
        &mut self,
        profile: Option<HostVisitProfile>,
    ) -> Result<(), String> {
        if profile.is_some() && self.dev.host_prefill_max_uses.unwrap_or(0) == 0 {
            return Err(
                "host_prefill_visit_profile requires positive host_prefill_max_uses".into(),
            );
        }
        self.dev.host_prefill_visit_profile = profile;
        Ok(())
    }
    /// Start whole-expert host batches before GPU submission when their result payload fits.
    pub fn set_host_prefill_overlap_output_bytes(
        &mut self,
        limit: Option<std::num::NonZeroU64>,
    ) -> Result<(), String> {
        self.set_host_prefill_overlap(limit, None)
    }

    /// Set the complete-layer result budget and optional single-call pair limit.
    pub fn set_host_prefill_overlap(
        &mut self,
        limit: Option<std::num::NonZeroU64>,
        single_call_limit: Option<usize>,
    ) -> Result<(), String> {
        if single_call_limit.is_some_and(|n| !(1..=128).contains(&n) || limit.is_none()) {
            return Err("host_prefill_single_call_limit requires host_prefill_overlap_output_bytes and 1..=128 pairs".into());
        }
        if limit.is_some()
            && (self.dev.host_prefill_max_uses.unwrap_or(0) == 0
                || self.dev.exl3_options.host_batch_width == 0)
        {
            return Err("host_prefill_overlap_output_bytes requires whole-expert sharding and a host batch width".into());
        }
        self.dev.host_prefill_overlap = limit.map(|output_bytes| HostPrefillOverlap {
            output_bytes,
            single_call_limit,
        });
        Ok(())
    }
    pub fn set_compact_rank_target(&mut self, target: Option<usize>) -> Result<(), String> {
        if target.is_some_and(|n| n == 0 || n > 65535 || !self.dev.exl3_expert_major_for_request) {
            return Err(
                "compact_rank_target requires expert-major prefill and 1..=65535 slots".into(),
            );
        }
        self.dev.compact_rank_target = target;
        Ok(())
    }

    /// Split each request's short convolutions into independent row tiles during prefill.
    pub fn set_convolution_row_tile(&mut self, tile: u16) {
        self.dev.convolution_row_tile = tile;
    }

    pub fn set_expert_wave_pair_tile(&mut self, tile: Option<usize>) -> Result<(), String> {
        if let Some(tile) = tile
            && !self.w.exl.as_ref().is_some_and(|s| s.contains_tile(tile))
        {
            return Err("expert_wave_pair_tile exceeds the reserved EXL3 pair workspace".into());
        }
        self.dev.expert_wave_pair_tile = tile;
        Ok(())
    }
    /// Host-to-device copies for expert weights since this route was opened.
    pub fn exl3_ranked_visit_layers(&self) -> u64 {
        self.dev.ranked_visit_layers.get()
    }
    pub fn exl3_transition_hint_layers(&self) -> u64 {
        self.dev.transition_hint_layers.get()
    }
    pub fn exl3_expert_upload_calls(&self) -> u64 {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.experts {
                LayerExperts::Paged(cache) => Some(cache.upload_calls),
                LayerExperts::Original(..) => None,
            })
            .sum()
    }

    /// Pageable miss copies into fresh and recycled device buffers.
    pub fn exl3_miss_buffer_counts(&self) -> (u64, u64) {
        self.layers
            .iter()
            .fold((0, 0), |(new, reused), layer| match &layer.experts {
                LayerExperts::Paged(cache) => {
                    (new + cache.miss_allocations, reused + cache.miss_reuses)
                }
                LayerExperts::Original(..) => (new, reused),
            })
    }

    /// Admit independently resumable contexts sharing this route's model and work buffers.
    pub fn reserve_sessions(&mut self, count: usize) -> Result<(), String> {
        if count == 0 {
            return Err("session count must be positive".into());
        }
        if count <= self.sessions.len() {
            return Ok(());
        }
        self.admit_sessions(std::iter::repeat_n(
            self.account.context,
            count - self.sessions.len(),
        ))
    }

    /// Add sessions with individual position limits, keeping the currently admitted sessions.
    pub fn add_session_contexts(&mut self, contexts: &[usize]) -> Result<(), String> {
        self.admit_sessions(contexts.iter().copied())
    }

    pub fn session_contexts(&self) -> Vec<usize> {
        self.sessions
            .iter()
            .map(|request| request.as_ref().map_or(self.context, |r| r.context))
            .collect()
    }

    /// Lengths of the live KV and convolution allocations, in session ID order.
    pub fn allocated_session_state_bytes(&self) -> Vec<usize> {
        self.sessions
            .iter()
            .map(|request| {
                let slots = request.as_ref().map_or(&self.slots, |r| &r.slots);
                slots
                    .iter()
                    .map(|s| s.kc.len() + s.vc.len() + s.convolution_bytes())
                    .sum()
            })
            .collect()
    }

    /// Bytes allocated by the driver for each session's KV planes and convolution history.
    pub fn backed_session_state_bytes(&self) -> Vec<usize> {
        self.sessions
            .iter()
            .map(|request| {
                request
                    .as_ref()
                    .map_or(&self.slots, |r| &r.slots)
                    .iter()
                    .map(|s| s.kc.physical_bytes() + s.vc.physical_bytes() + s.convolution_bytes())
                    .sum()
            })
            .collect()
    }

    fn available_after_reservations(&self) -> Result<usize, String> {
        let expert_reserve: usize = self
            .layers
            .iter()
            .map(|l| match &l.experts {
                LayerExperts::Paged(c) => c.unfilled_bytes(),
                LayerExperts::Original(..) => 0,
            })
            .sum();
        // Count active and parked sessions exactly once. Sample liability before free VRAM
        // so a simultaneous mapper grow can only make our admission estimate conservative.
        let mut unbacked = 0;
        if self.dev.exl3_options.on_demand_full_kv {
            for request in &self.sessions {
                for s in request.as_ref().map_or(&self.slots, |r| &r.slots) {
                    for plane in [&s.kc, &s.vc] {
                        unbacked += plane.reserved_bytes() - plane.physical_bytes();
                    }
                }
            }
        }
        Ok(self
            .dev
            .driver_free()?
            .0
            .saturating_sub(expert_reserve)
            .saturating_sub(unbacked))
    }

    fn admit_sessions(
        &mut self,
        contexts: impl ExactSizeIterator<Item = usize> + Clone,
    ) -> Result<(), String> {
        let additional = contexts.len();
        if additional == 0 {
            return Ok(());
        }
        self.shrink_borrowed_decode(0);
        let page = self.dev.full_kv_page()?;
        let free = self.available_after_reservations()?;
        let mut extra: usize = 0;
        for context in contexts.clone() {
            let mut required = self.account.session_state_bytes(context)?;
            if page.is_some() {
                for (src, layer) in self.slots.iter().zip(&self.plan.layers) {
                    let a = attention_of(layer)?;
                    if a.window.is_none() {
                        for bytes in src
                            .kv_format
                            .sizes((a.kv_heads * a.head_dim) as usize, context)?
                        {
                            let padding = full_plane_reservation(bytes, page)? - bytes;
                            required = required
                                .checked_add(padding)
                                .ok_or("session KV reservation overflow")?;
                        }
                    }
                }
            }
            extra = extra
                .checked_add(required)
                .ok_or("session count byte size overflow")?;
            if extra > free {
                return Err(format!(
                    "{additional} additional contexts require at least {extra} bytes, {free} available after expert-cache reservation"
                ));
            }
        }
        let mut admission = Vec::new();
        self.sessions
            .try_reserve_exact(additional)
            .map_err(|e| format!("session allocation: {e}"))?;
        admission
            .try_reserve_exact(additional)
            .map_err(|e| format!("session allocation: {e}"))?;
        for context in contexts {
            let mut slots = Vec::with_capacity(self.slots.len());
            for (src, layer) in self.slots.iter().zip(&self.plan.layers) {
                let a = attention_of(layer)?;
                let cap = match a.window {
                    Some(window) => window_capacity(
                        window,
                        self.dev
                            .exl3_options
                            .window_write_chunk(src.kv_format, self.chunk),
                        context,
                        self.dev.exl3_options.compact_window_kv,
                    )?,
                    None => context,
                };
                let [key_bytes, value_bytes] = src
                    .kv_format
                    .sizes((a.kv_heads * a.head_dim) as usize, cap)?;
                let pair = |p: &[CudaSlice<f32>; 2]| -> Result<_, String> {
                    Ok([self.dev.zeros(p[0].len())?, self.dev.zeros(p[1].len())?])
                };
                slots.push(SlotState {
                    kv_format: src.kv_format,
                    kc: self
                        .dev
                        .kv_plane(key_bytes, page.filter(|_| a.window.is_none()))?,
                    vc: self
                        .dev
                        .kv_plane(value_bytes, page.filter(|_| a.window.is_none()))?,
                    cap,
                    conv: [
                        pair(&src.conv[0])?,
                        pair(&src.conv[1])?,
                        pair(&src.conv[2])?,
                        pair(&src.conv[3])?,
                    ],
                });
            }
            admission.push(Some(SavedRequest {
                slots,
                context,
                position: 0,
                parity: 0,
                graphs: [None, None],
                warm: [false, false],
            }));
        }
        self.sessions.extend(admission);
        Ok(())
    }

    /// Captured CUDA graphs contain the router kernel selected at capture time.
    pub fn set_router_shortlist(&mut self, enabled: bool) {
        if self.dev.exl3_options.router_shortlist == enabled {
            return;
        }
        self.dev.exl3_options.router_shortlist = enabled;
        self.graphs = [None, None];
        self.warm = [false, false];
        for session in self.sessions.iter_mut().flatten() {
            session.graphs = [None, None];
            session.warm = [false, false];
        }
    }

    /// Switch request-local KV, convolution history and the graphs capturing their addresses.
    pub fn select_session(&mut self, id: usize) -> Result<(), String> {
        if id == self.active_session {
            return Ok(());
        }
        let mut next = self
            .sessions
            .get_mut(id)
            .and_then(Option::take)
            .ok_or_else(|| {
                format!(
                    "session {id} is outside the admitted session count {}",
                    self.sessions.len()
                )
            })?;
        std::mem::swap(&mut self.slots, &mut next.slots);
        std::mem::swap(&mut self.context, &mut next.context);
        std::mem::swap(&mut self.position, &mut next.position);
        std::mem::swap(&mut self.parity, &mut next.parity);
        std::mem::swap(&mut self.graphs, &mut next.graphs);
        std::mem::swap(&mut self.warm, &mut next.warm);
        self.sessions[self.active_session] = Some(next);
        self.active_session = id;
        Ok(())
    }

    /// Forget the request: position 0, empty caches, zero convolution history.
    pub fn reset(&mut self) -> Result<(), String> {
        self.position = 0;
        self.parity = 0;
        if self.dev.exl3_options.on_demand_full_kv {
            for slot in &mut self.slots {
                slot.kc.release_beyond(0);
                slot.vc.release_beyond(0);
            }
            for saved in self.sessions.iter_mut().flatten() {
                for slot in &mut saved.slots {
                    slot.kc.release_beyond(0);
                    slot.vc.release_beyond(0);
                }
            }
            self.dev.sync()?;
            for slot in &mut self.slots {
                slot.kc.reap();
                slot.vc.reap();
            }
            for saved in self.sessions.iter_mut().flatten() {
                for slot in &mut saved.slots {
                    slot.kc.reap();
                    slot.vc.reap();
                }
            }
        }
        for slot in &mut self.slots {
            for pair in &mut slot.conv {
                for conv in pair {
                    let zeros = vec![0f32; conv.len()];
                    self.dev.put(&zeros, conv)?;
                }
            }
        }
        for saved in self.sessions.iter_mut().flatten() {
            saved.position = 0;
            saved.parity = 0;
            for slot in &mut saved.slots {
                for pair in &mut slot.conv {
                    for conv in pair {
                        let zeros = vec![0f32; conv.len()];
                        self.dev.put(&zeros, conv)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The red arms of a gate run. Each arm is a wrong program of one class; asking for it on a
    /// route whose plan runs none of that class is refused, so a receipt never names an arm that
    /// did not run.
    pub fn set_red(&mut self, red: RedArms) -> Result<(), String> {
        let program = program(&self.plan)?;
        let float_layers = program
            .numerics
            .experts
            .iter()
            .filter(|e| e.activation == ExpertActivationMode::Float)
            .count();
        if red.dequant_bf16 && float_layers == 0 {
            return Err(
                "the dequant-bf16 red arm changes the float-class experts and this plan runs none"
                    .into(),
            );
        }
        self.red = red;
        Ok(())
    }

    pub fn red(&self) -> RedArms {
        self.red
    }

    #[allow(clippy::too_many_arguments)] // allow: one GEMM over one stored weight
    fn gemm_bf16(
        dev: &Dev,
        x: &CudaSlice<f32>,
        x_at: usize,
        w: &CudaSlice<u8>,
        y: &mut CudaSlice<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let st = &dev.st;
        dev.launched("memra_ink2g_gemm", unsafe {
            ffi::memra_ink2g_gemm(
                (dptr(x, st) + (x_at * 4) as u64) as *const c_void,
                k as i64,
                dptr(w, st) as *const c_void,
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
                1.0,
                FMT_BF16,
                0,
                std::ptr::null(),
                0,
                1,
                i32::from(m == 1),
                dptr_mut(y, st) as *mut c_void,
                n as i64,
                m as i32,
                n as i32,
                k as i32,
                dev.sp(),
            )
        })
    }

    #[allow(clippy::too_many_arguments)] // allow: one GEMM over one stacked bank
    fn gemm_bank(
        dev: &Dev,
        x: &CudaSlice<f32>,
        bank: &Bank,
        tiles: &CudaSlice<u32>,
        ntiles: usize,
        xdiv: usize,
        single: bool,
        y: &mut CudaSlice<f32>,
        round_bf16: bool,
    ) -> Result<(), String> {
        let st = &dev.st;
        let (ws, ss) = bank.strides();
        dev.launched("memra_ink2g_gemm", unsafe {
            ffi::memra_ink2g_gemm(
                dptr(x, st) as *const c_void,
                bank.k as i64,
                dptr(&bank.data, st) as *const c_void,
                dptr(&bank.scales, st) as *const c_void,
                ws,
                ss,
                dptr(&bank.amax, st) as *const f32,
                bank.denom,
                bank.fmt,
                i32::from(round_bf16),
                dptr(tiles, st) as *const u32,
                ntiles as i32,
                xdiv as i32,
                i32::from(single),
                dptr_mut(y, st) as *mut c_void,
                bank.n as i64,
                0,
                bank.n as i32,
                bank.k as i32,
                dev.sp(),
            )
        })
    }

    /// Depth mix of `states` (device pointers of `[rows, hidden]` buffers) with `nq` queries.
    #[allow(clippy::too_many_arguments)] // allow: the states, the queries and the output of one mix
    fn mix(
        dev: &Dev,
        states: &[u64],
        queries: &CudaSlice<f32>,
        nq: usize,
        eps: f64,
        out: &mut CudaSlice<f32>,
        out_stride: usize,
        rows: usize,
        hidden: usize,
        scr: &mut CudaSlice<f64>,
    ) -> Result<(), String> {
        let st = &dev.st;
        let ptrs: Vec<*const f32> = states.iter().map(|p| *p as *const f32).collect();
        // the kernel's out is __restrict__: no state may live in it
        let lo = dptr(out, st);
        let hi = lo + (out.len() * 4) as u64;
        if states.iter().any(|p| *p >= lo && *p < hi) {
            return Err("the depth mix reads a state from its own output".into());
        }
        dev.launched("memra_ink2g_mix", unsafe {
            ffi::memra_ink2g_mix(
                ptrs.as_ptr(),
                ptrs.len() as i32,
                dptr(queries, st) as *const f32,
                nq as i32,
                eps,
                dptr_mut(out, st) as *mut f32,
                out_stride as i64,
                rows as i32,
                hidden as i32,
                dptr_mut(scr, st) as *mut f64,
                scr.len() as i64,
                dev.sp(),
            )
        })
    }

    fn reserve_verify_prefixes(&mut self, rows: usize) -> Result<(), String> {
        if self
            .verify_prefixes
            .as_ref()
            .is_some_and(|scratch| scratch.rows >= rows)
        {
            return Ok(());
        }
        let mut elements: usize = 0;
        let mut offsets = vec![[(0, 0); 4]; self.slots.len()];
        for visit in &self.visits {
            let layer = &self.layers[visit.physical_layer as usize];
            for (i, conv) in [&layer.kconv, &layer.vconv, &layer.oconv, &layer.mconv]
                .iter()
                .enumerate()
            {
                offsets[visit.slot as usize][i] = (elements, conv.channels);
                let size = (conv.kernel - 1 + rows)
                    .checked_mul(conv.channels)
                    .ok_or("convolution prefix too large")?;
                elements = elements
                    .checked_add(size)
                    .ok_or("combined convolution prefixes too large")?;
            }
        }
        self.shrink_borrowed_decode(0);
        if self.dev.exl3_options.on_demand_full_kv
            && elements
                .checked_mul(size_of::<f32>())
                .ok_or("verification scratch overflow")?
                > self.available_after_reservations()?
        {
            return Err(
                "verification scratch exceeds free VRAM after KV and expert reservations".into(),
            );
        }
        self.verify_prefixes = Some(VerifyPrefixes {
            data: self.dev.zeros(elements)?,
            rows,
            offsets,
        });
        Ok(())
    }

    fn restore_verify_prefixes(&mut self, destination: usize, rows: usize) -> Result<(), String> {
        let scratch = self
            .verify_prefixes
            .as_ref()
            .ok_or("missing verified convolution prefixes")?;
        let base = dptr(&scratch.data, &self.dev.st);
        for (slot, offsets) in self.slots.iter_mut().zip(&scratch.offsets) {
            for (buffers, &(offset, channels)) in slot.conv.iter_mut().zip(offsets) {
                let dst = &mut buffers[destination];
                let src = base + ((offset + rows * channels) * 4) as u64;
                self.dev.copies.set(self.dev.copies.get() + 1);
                ck("restore verified convolution history", unsafe {
                    ffi::memra_ink2g_copy(
                        dptr_mut(dst, &self.dev.st) as *mut c_void,
                        src as *const c_void,
                        (dst.len() * 4) as i64,
                        self.dev.sp(),
                    )
                })?;
            }
        }
        Ok(())
    }

    /// Save exactly the previously committed local KV rows this speculative write can overwrite.
    /// Even at a cold prefix, a write longer than the entire ring can evict its early proposed rows.
    fn snapshot_window_rows(
        &self,
        session: usize,
        position: u64,
        writes: usize,
        saved: &mut Vec<SavedWindowRows>,
    ) -> Result<bool, String> {
        let options = &self.dev.exl3_options;
        let mut needs_replay = false;
        if !options.compact_window_kv
            || options.packed_window_tile == 0
            || writes <= options.packed_window_tile
        {
            return Ok(false);
        }
        let slots = self.sessions[session]
            .as_ref()
            .map_or(&self.slots, |s| &s.slots);
        for (layer, (slot, plan)) in slots.iter().zip(&self.plan.layers).enumerate() {
            let Some(window) = attention_of(plan)?.window else {
                continue;
            };
            if slot.kv_format.packed_bits().is_none() {
                continue;
            }
            needs_replay |= writes > slot.cap;
            for rows in window_ring::overwritten_ranges(
                position,
                writes,
                (window as usize).min(slot.cap),
                slot.cap,
            ) {
                if rows.is_empty() {
                    continue;
                }
                let read = |plane: &KvPlane| {
                    let stride = plane.len() / slot.cap;
                    self.dev
                        .down(plane, rows.start * stride, rows.len() * stride)
                };
                let keys = read(&slot.kc)?;
                let values = read(&slot.vc)?;
                let bytes = keys.len() + values.len();
                saved.push(SavedWindowRows {
                    session,
                    layer,
                    first_row: rows.start,
                    keys,
                    values,
                });
                self.dev
                    .window_backup_bytes
                    .set(self.dev.window_backup_bytes.get() + bytes as u64);
            }
        }
        Ok(needs_replay)
    }

    fn restore_window_rows(&mut self, saved: &[SavedWindowRows]) -> Result<(), String> {
        for entry in saved {
            let slots = self.sessions[entry.session]
                .as_mut()
                .map_or(&mut self.slots, |s| &mut s.slots);
            let slot = &mut slots[entry.layer];
            for (plane, data) in [(&mut slot.kc, &entry.keys), (&mut slot.vc, &entry.values)] {
                let offset = entry.first_row * (plane.len() / slot.cap);
                self.dev
                    .st
                    .memcpy_htod(
                        data.as_slice(),
                        &mut plane.slice_mut(offset..offset + data.len()),
                    )
                    .map_err(|e| format!("restore window layer {}: {e:?}", entry.layer))?;
            }
        }
        if !saved.is_empty() {
            self.dev.sync()?;
        }
        Ok(())
    }

    fn recover_window_rows(&mut self, saved: &[SavedWindowRows]) -> Result<(), String> {
        if let Err(error) = self.restore_window_rows(saved) {
            let active = self.active_session;
            let affected: std::collections::BTreeSet<_> = saved.iter().map(|s| s.session).collect();
            for session in affected {
                self.select_session(session)?;
                self.reset()?;
            }
            self.select_session(active)?;
            return Err(format!("could not restore sliding window: {error}"));
        }
        Ok(())
    }

    /// Verify an anchor followed by proposed tokens. Return the accepted prefix and the
    /// target's next token, stopping at `eos` if supplied. Only returned tokens' predecessors
    /// enter the context. This is one speculative forward at most, so the old convolution
    /// buffers survive. A bounded ring restores displaced history before replaying a partial acceptance.
    pub fn verify_greedy(&mut self, inputs: &[u32], eos: Option<u32>) -> Result<Vec<u32>, String> {
        let position = self.position;
        let parity = self.parity;
        let mut windows = Vec::new();
        let evicts_proposals =
            self.snapshot_window_rows(self.active_session, position, inputs.len(), &mut windows)?;
        let save = self.prefix_commit
            && inputs.len() > 1
            && inputs.len() <= self.chunk
            && windows.is_empty()
            && !evicts_proposals
            && self.red == RedArms::default();
        let mut tokens = if save {
            self.reserve_verify_prefixes(inputs.len())?;
            let result = self.forward_body(inputs, Head::AllArgmax, None, false, None, true)?;
            self.resident_picks += self.resident_picks_per_row * inputs.len() as u64;
            result.argmax
        } else {
            self.forward(inputs, Head::AllArgmax, None)?.argmax
        };
        let committed = tokens
            .iter()
            .enumerate()
            .position(|(row, &next)| Some(next) == eos || inputs.get(row + 1) != Some(&next))
            .map_or(tokens.len(), |row| row + 1);
        tokens.truncate(committed);
        if committed < inputs.len() {
            self.position = position;
            self.parity = parity;
            if save {
                self.restore_verify_prefixes(1 - parity, committed)?;
                self.position += committed as u64;
                self.parity = 1 - parity;
            } else {
                self.recover_window_rows(&windows)?;
                self.forward(&inputs[..committed], Head::None, None)?;
            }
        }
        Ok(tokens)
    }

    /// Decode slot occupancy summed over layers: (filled, total).
    pub fn slot_occupancy(&self) -> (usize, usize) {
        self.layers
            .iter()
            .fold((0, 0), |(f, t), layer| match &layer.experts {
                LayerExperts::Paged(cache) => {
                    let (a, b) = cache.slot_occupancy();
                    (f + a, t + b)
                }
                _ => (f, t),
            })
    }

    /// Cache-aware routing (lossy; arXiv 2412.00099, 2611.28550): add `bonus` to the selection
    /// key of every VRAM-resident expert for the decodes that follow, until changed. 0 restores
    /// the checkpoint biases. Routing weights still come from the unbiased scores.
    pub fn set_residency_bonus(&mut self, bonus: f32) -> Result<(), String> {
        if bonus == self.residency_bias.0 {
            return Ok(());
        }
        let originals = std::mem::take(&mut self.residency_bias.1);
        for (layer, original) in self.layers.iter_mut().zip(&originals) {
            if let (Some(original), Some(bias)) = (original, layer.router_b.as_mut()) {
                self.dev.put(original, bias)?;
            }
        }
        self.residency_bias.0 = 0.0;
        if bonus != 0.0 {
            let mut saved = Vec::with_capacity(self.layers.len());
            for layer in &mut self.layers {
                let (LayerExperts::Paged(cache), Some(bias)) =
                    (&layer.experts, layer.router_b.as_mut())
                else {
                    saved.push(None);
                    continue;
                };
                let original: Vec<f32> = self.dev.down(bias, 0, bias.len())?;
                let mut raised = original.clone();
                for &id in cache.fixed_id_list() {
                    if let Some(b) = raised.get_mut(id as usize) {
                        *b += bonus;
                    }
                }
                self.dev.put(&raised, bias)?;
                saved.push(Some(original));
            }
            self.residency_bias = (bonus, saved);
        }
        self.dev.sync()
    }

    /// Diagnostic teacher-forced forward. Read the trained drafter's inputs in checkpoint
    /// tap order, each shaped `[rows, hidden]`, and the target's next ID for each row.
    pub fn draft_features(&mut self, inputs: &[u32]) -> Result<(Vec<Vec<f32>>, Vec<u32>), String> {
        let taps = program(&self.plan)?.drafter.taps.len();
        let mut features = vec![Vec::new(); taps];
        let out = self.forward_body(
            inputs,
            Head::AllArgmax,
            None,
            false,
            Some(&mut features),
            false,
        )?;
        self.resident_picks += self.resident_picks_per_row * inputs.len() as u64;
        Ok((features, out.argmax))
    }

    /// Measure a suffix at the current position, then restore the committed request history.
    /// Save displaced sliding KV and, for multi-call probes, the original convolution parity.
    /// Snapshot and restore are outside the clock.
    pub fn probe_suffix(
        &mut self,
        ids: &[u32],
        width: usize,
        count: usize,
    ) -> Result<SuffixTiming, String> {
        let base = self.position;
        let parity = self.parity;
        let writes =
            checked_suffix_writes(base, self.context, self.chunk, ids.len(), width, count)?;
        if ids.iter().any(|&t| t >= self.plan.vocab_size) {
            return Err("suffix probe token outside the vocabulary".into());
        }
        self.dev.sync()?;
        let mut windows = Vec::new();
        self.snapshot_window_rows(self.active_session, base, writes, &mut windows)?;
        let mut histories = Vec::new();
        if ids.len() > width || count > 1 {
            for pair in self.slots.iter().flat_map(|s| &s.conv) {
                histories.push(self.dev.down(&pair[parity], 0, pair[parity].len())?);
            }
        }
        let saved_convolution_bytes = histories
            .iter()
            .map(|h| std::mem::size_of_val(&h[..]))
            .sum();
        let run = (|| {
            let mut tokens = Vec::with_capacity(count);
            let start = std::time::Instant::now();
            let chunks = ids.chunks(width);
            let last = chunks.len() - 1;
            for (i, rows) in chunks.enumerate() {
                let head = if i == last {
                    Head::LastArgmax
                } else {
                    Head::None
                };
                tokens.extend(self.forward(rows, head, None)?.argmax);
            }
            let first_token_s = start.elapsed().as_secs_f64();
            for _ in 1..count {
                let previous = *tokens.last().ok_or("suffix probe missing greedy head")?;
                tokens.extend(self.decode_token(previous, None)?.argmax);
            }
            self.dev.sync()?;
            let elapsed_s = start.elapsed().as_secs_f64();
            if self.position != base + writes as u64 || tokens.len() != count {
                return Err("suffix probe produced the wrong number of rows or heads".into());
            }
            Ok(SuffixTiming {
                tokens,
                first_token_s,
                elapsed_s,
                saved_convolution_bytes,
                saved_window_bytes: windows.iter().map(|s| s.keys.len() + s.values.len()).sum(),
            })
        })();
        // Restore even after a partially executed forward. A failed restore invalidates the
        // session, so callers cannot append to a prefix whose convolution history is uncertain.
        let restore = (|| {
            self.restore_window_rows(&windows)?;
            for (pair, history) in self
                .slots
                .iter_mut()
                .flat_map(|s| &mut s.conv)
                .zip(&histories)
            {
                self.dev.put(history, &mut pair[parity])?;
            }
            self.dev.sync()
        })();
        if let Err(error) = restore {
            self.reset()?;
            return Err(format!("suffix probe restore failed: {error}"));
        }
        self.position = base;
        self.parity = parity;
        run
    }

    /// One chunk of rows through every slot. `tokens.len() <= self.chunk`.
    pub fn forward(
        &mut self,
        tokens: &[u32],
        head: Head,
        obs: Option<&mut (dyn Observer + '_)>,
    ) -> Result<CallOut, String> {
        let out = self.dispatch_forward(tokens, head, obs)?;
        self.resident_picks += self.resident_picks_per_row * tokens.len() as u64;
        Ok(out)
    }

    /// Bound the packed attention score workspace for a matched trial in the same allocation.
    /// Keep the configured value-fold scratch and the separate float attention limit intact.
    pub fn with_packed_score_rows<T>(
        &mut self,
        rows: Option<usize>,
        run: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let Some(rows) = rows else { return run(self) };
        if rows == 0 || rows > self.account.attention_score_rows {
            return Err("packed_score_rows is outside the reserved workspace".into());
        }
        let layout = self.w.projection_layout;
        let words = attention_workspace_words(
            layout.max_heads,
            self.w.asc_ld,
            layout.max_query_width,
            self.dev.exl3_options.attention_value_chunk,
            rows,
        )?;
        if words > layout.score_words {
            return Err("packed score budget exceeds allocation".into());
        }
        let previous = std::mem::replace(&mut self.w.packed_score_words, words);
        let result = run(self);
        self.w.packed_score_words = previous;
        result
    }

    /// Limit single-token decode for one request. The launch policy sets the upper bound.
    /// Prompt and multi-row work continue to use their respective rank limits.
    pub fn with_single_decode_host_limit<T>(
        &mut self,
        requested: Option<usize>,
        run: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let Some(limit) = requested else {
            return run(self);
        };
        let options = &mut self.dev.exl3_options;
        if limit > options.decode_host_ranks(1) {
            return Err("single_decode_host_ranks exceeds the configured decode limit".into());
        }
        let previous = options.host_single_decode_ranks.replace(limit);
        let result = run(self);
        self.dev.exl3_options.host_single_decode_ranks = previous;
        result
    }

    fn with_decode_host_ranks<T>(
        &mut self,
        rows: usize,
        run: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let options = &mut self.dev.exl3_options;
        let previous = options.host_expert_ranks;
        options.host_expert_ranks = options.decode_host_ranks(rows);
        let previous_prefill = self.dev.host_prefill_max_uses.take();
        let previous_floor = self.dev.exl3_gpu_miss_floor_for_call;
        self.dev.exl3_gpu_miss_floor_for_call = if rows == 1 {
            options.single_decode_gpu_miss_floor
        } else {
            0
        };
        let result = run(self);
        self.dev.host_prefill_max_uses = previous_prefill;
        self.dev.exl3_gpu_miss_floor_for_call = previous_floor;
        self.dev.exl3_options.host_expert_ranks = previous;
        result
    }

    /// Advance a generated token. A one-token prompt continues to use the prompt rank limit.
    pub fn decode_token(
        &mut self,
        token: u32,
        obs: Option<&mut (dyn Observer + '_)>,
    ) -> Result<CallOut, String> {
        self.with_decode_host_ranks(1, |route| route.forward(&[token], Head::LastArgmax, obs))
    }

    /// Scope measured packed BF16 kernels to this joint decode call, including error returns.
    pub fn with_small_bf16_plan<T>(
        &mut self,
        plan: SmallBf16Plan,
        run: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let previous = std::mem::replace(&mut self.dev.small_bf16_plan, plan);
        let result = run(self);
        self.dev.small_bf16_plan = previous;
        result
    }

    /// Use the CPU for the dense C8 router projection only. Restore request policy on errors.
    pub fn with_host_router<T>(
        &mut self,
        threads: usize,
        rows: usize,
        split: bool,
        run: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        if threads != 0
            && (threads > 24
                || rows != 8
                || split
                || !host_router::available()
                || self.layers.iter().any(|l| !l.host_router.supported()))
        {
            return Err("host_router_threads requires 1..24 threads, an AVX2/FMA host and eight unsplit BF16 router rows".into());
        }
        let previous = std::mem::replace(&mut self.dev.host_router_threads, threads);
        let result = run(self);
        self.dev.host_router_threads = previous;
        result
    }

    /// Use the shared Q8 score and value launches only during this request.
    pub fn with_joint_q8_attention<T>(
        &mut self,
        enable: bool,
        run: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let previous = std::mem::replace(&mut self.dev.joint_q8_attention, enable);
        let result = run(self);
        self.dev.joint_q8_attention = previous;
        result
    }

    /// Advance each listed session by one token in a shared forward. Rows retain their own
    /// positions and histories, including when sessions have unequal context limits.
    pub fn decode_sessions(
        &mut self,
        batch: &[(usize, u32)],
        logits: bool,
    ) -> Result<(Vec<u64>, CallOut), String> {
        if let Some(spans) = self.span_rows.take() {
            // Teacher-forced spans: every row of every span runs on the decode path and
            // returns its argmax (and logits on request).
            let rows: usize = spans.iter().map(|(_, t)| t.len()).sum();
            return self.with_decode_host_ranks(rows, |route| {
                route.forward_session_chunks_rows(
                    spans.iter().map(|(id, t)| (*id, None, t.as_slice(), true)),
                    logits,
                    true,
                )
            });
        }
        self.with_decode_host_ranks(batch.len(), |route| {
            route.forward_session_chunks(
                batch
                    .iter()
                    .map(|(id, token)| (*id, None, std::slice::from_ref(token), true)),
                logits,
            )
        })
    }

    /// Schedule distinct simultaneous decode rows by expert. Reuse previously loaded
    /// decode slots when requested and restore the caller's prompt policy on return.
    pub fn decode_sessions_expert_major(
        &mut self,
        batch: &[(usize, u32)],
        logits: bool,
        retain: bool,
    ) -> Result<(Vec<u64>, CallOut), String> {
        self.decode_sessions_with_expert_transfer(batch, logits, retain, None)
    }

    /// Score the current GPU-owned joint decode routes using four continuous client grants.
    pub fn decode_sessions_with_visit_retention(
        &mut self,
        batch: &[(usize, u32)],
        logits: bool,
        transfer: Option<&str>,
    ) -> Result<(Vec<u64>, CallOut), String> {
        self.decode_sessions_with_visit_products(
            batch,
            logits,
            transfer,
            JointExpertProducts::default(),
        )
    }

    pub fn decode_sessions_with_visit_products(
        &mut self,
        batch: &[(usize, u32)],
        logits: bool,
        transfer: Option<&str>,
        products: JointExpertProducts,
    ) -> Result<(Vec<u64>, CallOut), String> {
        self.decode_sessions_with_visit_policy(
            batch,
            logits,
            transfer,
            VisitScoring::FourGrants,
            products,
        )
    }

    pub fn decode_sessions_with_visit_scoring(
        &mut self,
        batch: &[(usize, u32)],
        logits: bool,
        transfer: Option<&str>,
        scoring: VisitScoring,
    ) -> Result<(Vec<u64>, CallOut), String> {
        self.decode_sessions_with_visit_policy(
            batch,
            logits,
            transfer,
            scoring,
            JointExpertProducts::default(),
        )
    }

    pub fn decode_sessions_with_visit_policy(
        &mut self,
        batch: &[(usize, u32)],
        logits: bool,
        transfer: Option<&str>,
        scoring: VisitScoring,
        products: JointExpertProducts,
    ) -> Result<(Vec<u64>, CallOut), String> {
        if scoring == VisitScoring::Transitions && !self.layers.iter().all(|layer|
            matches!(&layer.experts, LayerExperts::Paged(c) if c.transition_hints.is_some()))
        {
            return Err("transition retention needs an expert hint table for every layer".into());
        }
        if batch.is_empty()
            || batch.len() > 8
            || self.dev.exl3_options.decode_host_ranks(batch.len()) != 0
        {
            return Err("visit retention requires one to eight GPU-owned decode rows".into());
        }
        let mut sessions = Vec::with_capacity(batch.len());
        let span_lens: Option<Vec<(usize, usize)>> = self
            .span_rows
            .as_ref()
            .map(|spans| spans.iter().map(|(id, t)| (*id, t.len())).collect());
        let rows_of = |id: usize| {
            span_lens
                .as_ref()
                .and_then(|s| s.iter().find(|(sid, _)| *sid == id).map(|(_, n)| *n))
                .unwrap_or(1)
        };
        if span_lens
            .as_ref()
            .is_some_and(|s| s.iter().map(|(_, n)| n).sum::<usize>() > 8)
        {
            return Err("visit retention requires one to eight GPU-owned decode rows".into());
        }
        for &(id, _) in batch {
            let state = self
                .sessions
                .get(id)
                .ok_or("visit retention session out of range")?;
            let base = state.as_ref().map_or(self.position, |s| s.position);
            for row in 0..rows_of(id) {
                sessions.push((id, base + row as u64));
            }
        }
        let previous = self.dev.decode_visit_sessions.replace((scoring, sessions));
        let result =
            self.decode_sessions_with_wave_products(batch, logits, true, transfer, products);
        self.dev.decode_visit_sessions = previous;
        result
    }

    /// Select how this joint decode uploads experts still missing from its retained slots.
    pub fn decode_sessions_with_expert_transfer(
        &mut self,
        batch: &[(usize, u32)],
        logits: bool,
        retain: bool,
        transfer: Option<&str>,
    ) -> Result<(Vec<u64>, CallOut), String> {
        self.decode_sessions_with_wave_products(
            batch,
            logits,
            retain,
            transfer,
            JointExpertProducts::default(),
        )
    }

    pub fn decode_sessions_with_wave_products(
        &mut self,
        batch: &[(usize, u32)],
        logits: bool,
        retain: bool,
        transfer: Option<&str>,
        products: JointExpertProducts,
    ) -> Result<(Vec<u64>, CallOut), String> {
        let previous = (
            self.dev.exl3_reuse_for_request,
            self.dev.exl3_expert_major_for_request,
            self.dev.exl3_grouped_products_for_request,
            self.dev.exl3_mapped_gate_up_for_request,
            self.dev.expert_wave_pair_tile,
            self.dev.compact_rank_target,
            self.dev.host_prefill_max_uses,
            self.dev.host_prefill_cpu_bytes_per_pair,
            self.dev.host_prefill_overlap,
            self.dev.host_prefill_expert_batches,
            self.dev.exl3_joint_decode_retention,
            self.dev.wave_transfer_mode,
        );
        let profile = self.dev.host_prefill_visit_profile.take();
        let result = self
            .dev
            .set_expert_prefill_for_request(Some(true), true)
            .and_then(|()| {
                self.dev.exl3_joint_decode_retention = retain;
                self.dev
                    .set_grouped_expert_products_for_request(products.grouped_expert_products)?;
                self.dev
                    .set_mapped_gate_up_for_request(products.mapped_gate_up);
                let mode = wave_transfer::Mode::parse(transfer)?;
                if mode == wave_transfer::Mode::FirstFour
                    && (batch.len() != 8 || self.dev.exl3_options.decode_host_ranks(8) != 0)
                {
                    return Err("first_four requires eight GPU-owned decode rows".into());
                }
                self.dev.configure_expert_transfer(mode)?;
                self.decode_sessions(batch, logits)
            });
        self.dev.host_prefill_visit_profile = profile;
        (
            self.dev.exl3_reuse_for_request,
            self.dev.exl3_expert_major_for_request,
            self.dev.exl3_grouped_products_for_request,
            self.dev.exl3_mapped_gate_up_for_request,
            self.dev.expert_wave_pair_tile,
            self.dev.compact_rank_target,
            self.dev.host_prefill_max_uses,
            self.dev.host_prefill_cpu_bytes_per_pair,
            self.dev.host_prefill_overlap,
            self.dev.host_prefill_expert_batches,
            self.dev.exl3_joint_decode_retention,
            self.dev.wave_transfer_mode,
        ) = previous;
        result
    }

    pub fn prefill_sessions(
        &mut self,
        batch: &[SessionChunk<'_>],
        logits: bool,
    ) -> Result<(Vec<u64>, CallOut), String> {
        self.forward_session_chunks(
            batch
                .iter()
                .map(|s| (s.session, Some(s.position), s.tokens, s.emit)),
            logits,
        )
    }

    pub fn prefill_sessions_with_retention(
        &mut self,
        batch: &[SessionChunk<'_>],
        logits: bool,
        per_layer: usize,
    ) -> Result<(Vec<u64>, CallOut), String> {
        if !self.dev.exl3_expert_major_for_request || !self.dev.exl3_reuse_for_request {
            return Err("prompt retention requires expert-major staged prefill".into());
        }
        let mut tail_rows = Vec::new();
        for span in batch {
            let end = tail_rows
                .len()
                .checked_add(span.tokens.len())
                .filter(|&n| n <= self.chunk)
                .ok_or("prompt retention exceeds chunk capacity")?;
            let tail = span.tokens.len().min(8);
            tail_rows.resize(end - tail, false);
            tail_rows.resize(end, true);
        }
        let previous = self
            .dev
            .exl3_prompt_retention
            .replace(decode_slots::PromptRetention {
                tail_rows,
                per_layer,
            });
        let result = self.prefill_sessions(batch, logits);
        self.dev.exl3_prompt_retention = previous;
        result
    }

    fn forward_session_chunks<'input>(
        &mut self,
        batch: impl ExactSizeIterator<Item = (usize, Option<u64>, &'input [u32], bool)>,
        logits: bool,
    ) -> Result<(Vec<u64>, CallOut), String> {
        self.forward_session_chunks_rows(batch, logits, false)
    }

    /// As `forward_session_chunks`; `all_rows` returns every row of every span.
    fn forward_session_chunks_rows<'input>(
        &mut self,
        batch: impl ExactSizeIterator<Item = (usize, Option<u64>, &'input [u32], bool)>,
        logits: bool,
        all_rows: bool,
    ) -> Result<(Vec<u64>, CallOut), String> {
        let count = batch.len();
        if count == 0 || count > self.chunk {
            return Err(format!("session batch size must be in 1..={}", self.chunk));
        }
        let mut spans: Vec<SessionSpan> = Vec::with_capacity(count);
        let mut tokens = Vec::with_capacity(count);
        let mut selected = None;
        for (id, expected, input, emit) in batch {
            let saved = self
                .sessions
                .get(id)
                .ok_or_else(|| format!("unknown session {id}"))?;
            let saved_id = saved.as_ref().map(|_| id);
            if spans.iter().any(|s| s.saved == saved_id) {
                return Err(format!("session {id} occurs twice in the batch"));
            }
            let (position, context, parity) = saved
                .as_ref()
                .map_or((self.position, self.context, self.parity), |r| {
                    (r.position, r.context, r.parity)
                });
            if expected.is_some_and(|p| p != position) {
                return Err(format!(
                    "session {id} has position {position}, expected {expected:?}"
                ));
            }
            let rows = input.len();
            if rows == 0 || rows > self.chunk - tokens.len() {
                return Err(format!(
                    "empty span or more than {} rows across sessions",
                    self.chunk
                ));
            }
            if position
                .checked_add(rows as u64)
                .is_none_or(|end| end > context as u64)
                || input.iter().any(|&t| t >= self.plan.vocab_size)
            {
                return Err(format!(
                    "invalid token or exhausted context for session {id}"
                ));
            }
            let first = tokens.len();
            // Ordinary joint decode emits every row and needs no index allocation.
            if !all_rows && selected.is_none() && (rows != 1 || !emit) {
                selected = Some((0..first).collect::<Vec<_>>());
            }
            if emit && let Some(picks) = &mut selected {
                picks.push(first + rows - 1);
            }
            spans.push(SessionSpan {
                saved: saved_id,
                first,
                rows,
                position,
                parity,
            });
            tokens.extend_from_slice(input);
        }
        let head = if logits { Head::All } else { Head::AllArgmax };
        let output = self.forward_body_spans(
            &tokens,
            head,
            None,
            false,
            None,
            false,
            &spans,
            selected.as_deref(),
        )?;
        self.resident_picks += self.resident_picks_per_row * tokens.len() as u64;
        Ok((spans.iter().map(|span| span.position).collect(), output))
    }

    fn dispatch_forward(
        &mut self,
        tokens: &[u32],
        head: Head,
        obs: Option<&mut (dyn Observer + '_)>,
    ) -> Result<CallOut, String> {
        let graphable = !self.has_paged_experts
            && !self.dev.exl3_options.on_demand_full_kv
            && !self.graph_off
            && tokens.len() == 1
            && head == Head::LastArgmax
            && obs.is_none()
            && self.red == RedArms::default()
            && self.fail_after_slot.is_none()
            && self.position < self.context as u64
            && tokens[0] < self.plan.vocab_size;
        if !graphable {
            return self.forward_body(tokens, head, obs, false, None, false);
        }
        let p = self.parity;
        if self.graphs[p].is_none() {
            if !self.warm[p] {
                let out = self.forward_body(tokens, head, None, false, None, false)?;
                self.warm[p] = true;
                return Ok(out);
            }
            // capture one step: the token and the position go up first, outside the graph
            self.dev.bind()?;
            self.dev.put(tokens, &mut self.w.tok)?;
            self.dev.put(&[self.position as i64], &mut self.w.posd)?;
            self.dev
                .st
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                .map_err(|e| format!("begin_capture: {e:?}"))?;
            let body = self.forward_body(tokens, head, None, true, None, false);
            let graph = self
                .dev
                .st
                .end_capture(
                    sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
                )
                .map_err(|e| format!("end_capture: {e:?}"))?;
            body?;
            self.graphs[p] = Some(graph.ok_or("an empty decode graph")?);
        } else {
            self.dev.bind()?;
            self.dev.put(tokens, &mut self.w.tok)?;
            self.dev.put(&[self.position as i64], &mut self.w.posd)?;
        }
        let graph = self.graphs[p].as_ref().ok_or("no decode graph")?;
        graph.launch().map_err(|e| format!("graph launch: {e:?}"))?;
        self.dev.launches.set(self.dev.launches.get() + 1);
        self.graph_steps.set(self.graph_steps.get() + 1);
        let argmax = self.dev.down(&self.w.best, 0, 1)?;
        // the step succeeded: commit the position and the conv histories it wrote
        self.position += 1;
        self.parity = 1 - p;
        Ok(CallOut {
            argmax,
            logits: Vec::new(),
        })
    }

    /// One chunk of rows through every slot. capture: the stream is capturing a decode graph; the
    /// token and position are already on the device, nothing is read back and nothing commits.
    fn forward_body(
        &mut self,
        tokens: &[u32],
        head: Head,
        obs: Option<&mut (dyn Observer + '_)>,
        capture: bool,
        features: Option<&mut [Vec<f32>]>,
        save_prefixes: bool,
    ) -> Result<CallOut, String> {
        let span = SessionSpan {
            saved: None,
            first: 0,
            rows: tokens.len(),
            position: self.position,
            parity: self.parity,
        };
        if self.position as usize + span.rows > self.context {
            return Err(format!(
                "position {} is past the route's context of {}",
                self.position as usize + span.rows,
                self.context
            ));
        }
        self.forward_body_spans(
            tokens,
            head,
            obs,
            capture,
            features,
            save_prefixes,
            &[span],
            None,
        )
    }

    #[allow(clippy::too_many_arguments)] // observers and capture options belong to the existing forward
    fn forward_body_spans(
        &mut self,
        tokens: &[u32],
        head: Head,
        obs: Option<&mut (dyn Observer + '_)>,
        capture: bool,
        features: Option<&mut [Vec<f32>]>,
        save_prefixes: bool,
        spans: &[SessionSpan],
        selected_heads: Option<&[usize]>,
    ) -> Result<CallOut, String> {
        // Positions and convolution parity commit together at the end of the forward.
        // Preserve any earlier window rows a failed bulk write could otherwise expose.
        let mut saved = Vec::new();
        let options = self.dev.exl3_options;
        if options.compact_window_kv
            && options.packed_window_tile != 0
            && tokens.len() > options.packed_window_tile
        {
            for span in spans {
                self.snapshot_window_rows(
                    span.saved.unwrap_or(self.active_session),
                    span.position,
                    span.rows,
                    &mut saved,
                )?;
            }
        }
        let result = self.execute_body_spans(
            tokens,
            head,
            obs,
            capture,
            features,
            save_prefixes,
            spans,
            selected_heads,
        );
        if result.is_err() && !saved.is_empty() {
            self.recover_window_rows(&saved)?;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_body_spans(
        &mut self,
        tokens: &[u32],
        head: Head,
        mut obs: Option<&mut (dyn Observer + '_)>,
        capture: bool,
        mut features: Option<&mut [Vec<f32>]>,
        save_prefixes: bool,
        spans: &[SessionSpan],
        selected_heads: Option<&[usize]>,
    ) -> Result<CallOut, String> {
        let rows = tokens.len();
        if rows == 0 || rows > self.chunk {
            return Err(format!(
                "a call of {rows} rows; the route holds 1..={}",
                self.chunk
            ));
        }
        let vocab = self.plan.vocab_size;
        if let Some(bad) = tokens.iter().find(|t| **t >= vocab) {
            return Err(format!("token {bad} outside the vocabulary of {vocab}"));
        }
        self.prepare_borrowed_decode(
            spans,
            (rows == 1 && self.dev.exl3_decode_slots_for_request)
                || self.dev.exl3_joint_decode_retention
                || self.dev.exl3_prompt_retention.is_some(),
        )?;
        let Self {
            dev,
            plan,
            visits,
            layers,
            slots,
            sessions,
            embed,
            embed_norm,
            unembed,
            out_norm,
            out_query,
            w,
            chunk,
            position,
            parity,
            red,
            fail_after_slot,
            softcap,
            keep,
            hidden,
            verify_prefixes,
            ..
        } = self;
        let (hidden, chunk, red, softcap, keep) = (*hidden, *chunk, *red, *softcap, *keep);
        dev.bind()?;
        let st = dev.st.clone();
        if dev.exl3_options.on_demand_full_kv {
            for &span in spans {
                let end = (span.position as usize)
                    .checked_add(span.rows)
                    .ok_or("KV position overflow")?;
                for index in 0..slots.len() {
                    let state = span.state(index, slots, sessions);
                    if state.kc.is_on_demand() {
                        for (name, plane) in [("keys", &mut state.kc), ("values", &mut state.vc)] {
                            let extent = end
                                .checked_mul(plane.len() / state.cap)
                                .ok_or("KV extent overflow")?;
                            plane
                                .ensure_mapped(extent)
                                .map_err(|e| format!("mapping layer {index} {name}: {e}"))?;
                        }
                    }
                }
            }
        }
        let prefix_buffer = if save_prefixes {
            let scratch = verify_prefixes
                .as_mut()
                .ok_or("unallocated verification scratch")?;
            Some((dptr_mut(&mut scratch.data, &st), &scratch.offsets))
        } else {
            None
        };
        let program = program(plan)?;
        let rh = chunk * hidden;
        // Only a captured single-token graph needs a position that changes on replay.
        let posd = if capture {
            dptr(&w.posd, &st)
        } else {
            dev.put(tokens, &mut w.tok)?;
            0
        };
        let (table, descriptors) = embed.pointers(dev);
        dev.launched("memra_ink2g_embed", unsafe {
            ffi::memra_ink2g_bf16_block_embed(
                table as *const c_void,
                descriptors as *const c_void,
                dptr(&w.tok, &st) as *const u32,
                dptr(embed_norm, &st) as *const f32,
                rms(&program.embedding_norm)?,
                dptr_mut(&mut w.h, &st) as *mut f32,
                rows as i32,
                hidden as i32,
                dev.sp(),
            )
        })?;

        let mut blocks: Vec<u32> = Vec::new();
        let mut prof_attn_ns = 0u64;
        let mut prof_mlp_ns = 0u64;
        let mut prof_aqkv_ns = 0u64;
        let mut prof_awo_ns = 0u64;
        let mut prof_mpre_ns = 0u64;
        let mut prof_mconv_ns = 0u64;
        let mut prof_step_t0 = std::time::Instant::now();
        if dev.prof_enabled {
            dev.prof_h2d_ns.set(0);
            dev.prof_gu_ns.set(0);
            dev.prof_dn_ns.set(0);
            dev.prof_eroute_ns.set(0);
            dev.prof_ed2h_ns.set(0);
            dev.prof_eswiglu_ns.set(0);
            let _ = dev.sync();
            prof_step_t0 = std::time::Instant::now();
        }
        let mut prelude_blocks: Option<Vec<u32>> = None;
        let mut bank: Option<Vec<u32>> = None;
        let mut pass = None;
        let can_layer_graph = !capture
            && !dev.prof_enabled
            && dev.layer_graphs_enabled
            && obs.is_none()
            && features.is_none()
            && !red.conv_state_dropped
            && prefix_buffer.is_none()
            && matches!(rows, 1 | 4);
        let mut span_key: u64 = rows as u64;
        for (idx, sp) in spans.iter().enumerate() {
            let sid = sp.saved.map_or(15u64, |s| (s as u64) & 15);
            let par = (sp.parity as u64) & 1;
            span_key |= ((sid << 1) | par) << (8 + idx * 6);
        }
        let pregate_layers: *const LayerW<'_> = layers.as_ptr();
        dev.pregate_pred.borrow_mut().clear();
        static PREGATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let pregate_on = *PREGATE
            .get_or_init(|| std::env::var("MEMRA_INKLING_PREGATE_PROBE").as_deref() == Ok("1"));
        for (visit_idx, &info) in visits.iter().enumerate() {
            let slot = info.slot;
            if info.pass != pass {
                match info.pass {
                    Some(0) => {
                        dev.copy(&mut w.prelude, &w.h, rows * hidden)?;
                        prelude_blocks = Some(blocks.clone());
                    }
                    Some(_) => {
                        let list = prelude_blocks
                            .as_ref()
                            .ok_or("a loop pass follows the first pass")?;
                        let after_first = blocks
                            .get(list.len() + 1..)
                            .ok_or("the first core layer starts a residual block")?;
                        bank = Some(after_first.to_vec());
                        dev.copy(&mut w.bank_h, &w.h, rows * hidden)?;
                        dev.copy(&mut w.h, &w.prelude, rows * hidden)?;
                        blocks = list.clone();
                    }
                    None => {}
                }
                pass = info.pass;
            }
            if let Some(values) = features.as_deref_mut()
                && let Some(index) =
                    program.drafter.taps.iter().position(|tap| {
                        *tap == memra_gguf::model_plan::DrafterTap::SlotInput { slot }
                    })
            {
                values[index] = dev.down(&w.h, 0, rows * hidden)?;
            }
            let layer = &plan.layers[slot as usize];
            let lw = &mut layers[info.physical_layer as usize];
            let a = attention_of(layer)?;
            let r = residual_of(layer)?;
            let m = moe_of(layer)?;
            let mix_eps = decimal(r.epsilon);
            let has_msg = info.message;
            let (heads, kvh, dim, rank, extent) = (
                a.query_heads as usize,
                a.kv_heads as usize,
                a.head_dim as usize,
                a.relative.rank as usize,
                a.relative.extent as usize,
            );
            let (qw, kvw) = (heads * dim, kvh * dim);
            let state_ptrs = |w: &Work, blocks: &[u32]| -> Vec<u64> {
                let mut s: Vec<u64> = blocks.iter().map(|b| dptr(&w.blocks[b], &st)).collect();
                s.push(dptr(&w.h, &st));
                s
            };
            let prof_a0 = if dev.prof_enabled {
                let _ = dev.sync();
                Some(std::time::Instant::now())
            } else {
                None
            };
            let layout = w.projection_layout;
            let base = dptr_mut(&mut w.projection_work, &st);
            let plane = |offset: usize| base + (offset * size_of::<f32>()) as u64;
            let pre_graph_key = (visit_idx, rows);
            let pre_replayed = if can_layer_graph {
                if let Some(g) = dev.pre_attn_graphs.borrow().get(&pre_graph_key) {
                    g.launch()
                        .map_err(|e| format!("pre_attn graph launch: {e:?}"))?;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            let pre_capturing = can_layer_graph && !pre_replayed;
            if pre_capturing {
                dev.st
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                    .map_err(|e| format!("pre_attn begin_capture: {e:?}"))?;
            }
            if !pre_replayed {
                if has_msg {
                    let (_, queries) = lw
                        .ctrl
                        .as_ref()
                        .ok_or("a message slot without controllers")?;
                    let list = bank
                        .as_ref()
                        .ok_or("a slot reads a message before any pass ran")?;
                    let mut states: Vec<u64> =
                        list.iter().map(|b| dptr(&w.blocks[b], &st)).collect();
                    states.push(dptr(&w.bank_h, &st));
                    Self::mix(
                        dev,
                        &states,
                        queries,
                        4,
                        mix_eps,
                        &mut w.msg,
                        rh,
                        rows,
                        hidden,
                        &mut w.dscr,
                    )?;
                }

                // ---- attention inputs: mix, controllers, norms. src[i] is a device pointer.
                let h_ptr = dptr(&w.h, &st);
                let mut src = [h_ptr; 3];
                if let Some((queries, count)) = &lw.attn_queries {
                    let states = state_ptrs(w, &blocks);
                    Self::mix(
                        dev,
                        &states,
                        queries,
                        *count,
                        mix_eps,
                        &mut w.mixed,
                        rh,
                        rows,
                        hidden,
                        &mut w.dscr,
                    )?;
                    let base = dptr(&w.mixed, &st);
                    for (i, s) in src.iter_mut().enumerate() {
                        *s = base + ((if *count == 3 { i } else { 0 }) * rh * 4) as u64;
                    }
                }
                if has_msg {
                    let lp = program.loop_plan.as_ref().ok_or("message outside a loop")?;
                    let (ctrls, _) = lw
                        .ctrl
                        .as_ref()
                        .ok_or("a message slot without controllers")?;
                    let xc = dptr_mut(&mut w.xc, &st);
                    let msg = dptr(&w.msg, &st);
                    for i in 0..3 {
                        let out = xc + (i * rh * 4) as u64;
                        dev.launched("memra_ink2g_controller", unsafe {
                            ffi::memra_ink2g_controller(
                                src[i] as *const f32,
                                (msg + (i * rh * 4) as u64) as *const f32,
                                dptr(&ctrls[i].down, &st) as *const c_void,
                                dptr(&ctrls[i].forget, &st) as *const c_void,
                                dptr(&ctrls[i].gain, &st) as *const c_void,
                                decimal(lp.controller_epsilon),
                                out as *mut f32,
                                rows as i32,
                                hidden as i32,
                                lp.gate_rank as i32,
                                dptr_mut(&mut w.dscr, &st) as *mut f64,
                                w.dscr.len() as i64,
                                dev.sp(),
                            )
                        })?;
                        src[i] = out;
                    }
                }
                let attn_eps = rms(&layer.pre_attention_norm)?;
                let xn = dptr_mut(&mut w.normalized, &st);
                let mixed = dptr_mut(&mut w.mixed, &st);
                let mut normed = qkv_norm_targets(xn, mixed, (rh * size_of::<f32>()) as u64, src);
                for i in 0..3 {
                    let norm_index = if lw.norms.len() == 3 { i } else { 0 };
                    // one launch where an earlier input had the same source and the same norm
                    if let Some(j) = (0..i).find(|j| {
                        src[*j] == src[i]
                            && (if lw.norms.len() == 3 { *j } else { 0 }) == norm_index
                    }) {
                        normed[i] = normed[j];
                        continue;
                    }
                    dev.launched("memra_ink2g_norm", unsafe {
                        ffi::memra_ink2g_norm(
                            src[i] as *const f32,
                            dptr(&lw.norms[norm_index], &st) as *const f32,
                            attn_eps,
                            normed[i] as *mut f32,
                            rows as i32,
                            hidden as i32,
                            dev.sp(),
                        )
                    })?;
                }
                let [xq, xk, xv] = normed;

                // ---- projections
                let mut projects = vec![
                    (xq, &lw.wq, plane(layout.query), qw),
                    (xq, &lw.wr, plane(layout.relative), heads * rank),
                    (xq, &lw.sink, plane(layout.sink), heads),
                    (xq, &lw.gate, plane(layout.gate), qw),
                    (xk, &lw.wk, plane(layout.key), kvw),
                    (xv, &lw.wv, plane(layout.value), kvw),
                ];
                if let Some((wp, groups)) = &lw.kconv.dynamic {
                    projects.push((xk, wp, plane(layout.dynamic_key), groups * lw.kconv.kernel));
                }
                if let Some((wp, groups)) = &lw.vconv.dynamic {
                    projects.push((
                        xv,
                        wp,
                        plane(layout.dynamic_value),
                        groups * lw.vconv.kernel,
                    ));
                }
                let mut jobs = Vec::with_capacity(projects.len());
                let mut tables = Vec::with_capacity(projects.len());
                let mut shared_jobs = Vec::new();
                let mut shared_tables = Vec::new();
                for (x, weight, y, n) in projects {
                    let method = dev.small_bf16_plan.method(rows, hidden, n);
                    let shared =
                        matches!(method, Some(small_bf16::SmallBf16Method::GroupedSharedRows))
                            || (method.is_none()
                                && (2..=8).contains(&rows)
                                && hidden <= 6144
                                && hidden.is_multiple_of(16));
                    if (rows == 1
                        || shared
                        || matches!(method, Some(small_bf16::SmallBf16Method::GroupedTiles)))
                        && let Some((ptr, table)) = weight.bf16_ptrs(dev)
                        && (rows == 1 || shared || table != 0)
                    {
                        let (batch, descriptors) = if shared {
                            (&mut shared_jobs, &mut shared_tables)
                        } else {
                            (&mut jobs, &mut tables)
                        };
                        batch.push((x, ptr, y, n));
                        descriptors.push(table);
                    } else {
                        let _pq0 = if dev.prof_enabled {
                            let _ = dev.sync();
                            Some(std::time::Instant::now())
                        } else {
                            None
                        };
                        weight.apply(dev, &mut w.exl, x, y, rows, hidden, n)?;
                        if let Some(t0) = _pq0 {
                            let _ = dev.sync();
                            prof_aqkv_ns += t0.elapsed().as_nanos() as u64;
                        }
                    }
                }
                let _pqj0 = if dev.prof_enabled {
                    let _ = dev.sync();
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                if !jobs.is_empty() {
                    bf16_jobs(dev, &jobs, rows, hidden, &tables, false)?;
                }
                if !shared_jobs.is_empty() {
                    bf16_jobs(dev, &shared_jobs, rows, hidden, &shared_tables, true)?;
                }
                if let Some(t0) = _pqj0 {
                    let _ = dev.sync();
                    prof_aqkv_ns += t0.elapsed().as_nanos() as u64;
                }
            }
            if pre_capturing {
                let graph = dev.st
                    .end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
                    .map_err(|e| format!("pre_attn end_capture: {e:?}"))?
                    .ok_or("empty pre_attn graph")?;
                graph
                    .launch()
                    .map_err(|e| format!("pre_attn first launch: {e:?}"))?;
                dev.pre_attn_graphs
                    .borrow_mut()
                    .insert(pre_graph_key, graph);
            }

            // ---- clip / tau epilogues on Q and R
            let (log_floor, alpha) = match a.log_scale {
                Some(scale) => (scale.floor as i32, decimal(scale.alpha)),
                None => (0, 0.0),
            };
            let conv = |span: SessionSpan,
                        index: usize,
                        dev: &Dev,
                        cw: &ConvW,
                        x: u64,
                        state: &mut [CudaSlice<f32>; 2],
                        dynamic: u64,
                        add: u64,
                        out: u64|
             -> Result<(), String> {
                let cur = span.parity;
                // read the committed history, write the next one into the other buffer
                let state_in = dptr(&state[cur], &st);
                let state_out = if red.conv_state_dropped {
                    0
                } else {
                    dptr_mut(&mut state[1 - cur], &st)
                };
                let prefix = prefix_buffer.map_or(0, |(base, offsets)| {
                    base + (4 * offsets[slot as usize][index].0) as u64
                });
                dev.launched("memra_ink2g_conv", unsafe {
                    ffi::memra_ink2g_conv_tiled(
                        i32::from(cw.dynamic.is_some()),
                        span.row_ptr(x, cw.channels) as *const f32,
                        state_in as *const f32,
                        state_out as *mut f32,
                        dptr(&cw.taps, &st) as *const f32,
                        cw.dynamic
                            .as_ref()
                            .map_or(0, |d| span.row_ptr(dynamic, d.1 * cw.kernel))
                            as *const f32,
                        cw.dynamic.as_ref().map_or(0, |d| d.1 as i32),
                        if add == 0 {
                            0
                        } else {
                            span.row_ptr(add, cw.channels)
                        } as *const f32,
                        span.row_ptr(out, cw.channels) as *mut f32,
                        span.rows as i32,
                        cw.channels as i32,
                        cw.kernel as i32,
                        prefix as *mut f32,
                        i32::from(dev.convolution_row_tile),
                        dev.sp(),
                    )
                })
            };
            // Packing each distinct session precedes both joint launches on the route stream.
            // Use the serial schedule when the score workspace cannot hold every live history.
            let opts = &dev.exl3_options;
            let fd_decode = std::env::var("MEMRA_INKLING_FD_DECODE").as_deref() == Ok("1");
            let mut joint_q8 = if dev.joint_q8_attention
                && !fd_decode
                && posd == 0
                && obs.is_none()
                && (heads, kvh, dim, rank, extent) == (48, 8, 128, 16, 1024)
                && opts.attention_value_chunk == 0
                && !opts.online_q8_attention
                && !opts.integer_q8_scores
                && !opts.split_value_signs
                && !opts.compact_score_heads
            {
                ragged_attention::Plan::new(
                    spans.iter().map(|&span| {
                        let state = span.state(slot as usize, slots, sessions);
                        (
                            span.first,
                            span.rows,
                            span.position,
                            state.cap,
                            state.kv_format == KvLayout::Q8,
                        )
                    }),
                    a.window.map(|w| w as usize),
                    w.packed_score_words,
                )
            } else {
                None
            };
            for &span in spans {
                let rows = span.rows;
                let pos0 = span.position;
                let ss = span.state(slot as usize, slots, sessions);
                let window = a.window.map_or(0, |n| (n as usize).min(ss.cap) as i32);
                let heads_k = |dev: &Dev,
                               mode: i32,
                               x: u64,
                               scale: Option<&CudaSlice<f32>>,
                               thr: f64,
                               eps: f64,
                               tau: bool,
                               dst: u64,
                               cap: usize,
                               nheads: usize,
                               width: usize|
                 -> Result<(), String> {
                    dev.launched("memra_ink2g_heads", unsafe {
                        ffi::memra_ink2g_heads(
                            mode,
                            x as *const f32,
                            scale.map_or(std::ptr::null(), |s| dptr(s, &st) as *const f32),
                            thr,
                            eps,
                            posd as *const i64,
                            pos0 as i64,
                            if tau { log_floor } else { 0 },
                            alpha,
                            dst as *mut f32,
                            cap as i64,
                            rows as i32,
                            nheads as i32,
                            width as i32,
                            dev.sp(),
                        )
                    })
                };
                let qb = span.row_ptr(plane(layout.query), qw);
                heads_k(
                    dev,
                    0,
                    qb,
                    lw.q_scale.as_ref(),
                    decimal(a.query_clip.threshold),
                    decimal(a.query_clip.epsilon),
                    true,
                    qb,
                    0,
                    heads,
                    dim,
                )?;
                let rb = span.row_ptr(plane(layout.relative), heads * rank);
                heads_k(
                    dev,
                    0,
                    rb,
                    lw.r_scale.as_ref(),
                    decimal(a.relative.clip.threshold),
                    decimal(a.relative.clip.epsilon),
                    true,
                    rb,
                    0,
                    heads,
                    rank,
                )?;

                // ---- K and V: short convolution with the slot's history, clip / norm into the cache
                let kcv = plane(layout.convolved_key);
                let vcv = plane(layout.convolved_value);
                conv(
                    span,
                    0,
                    dev,
                    &lw.kconv,
                    plane(layout.key),
                    &mut ss.conv[0],
                    plane(layout.dynamic_key),
                    0,
                    kcv,
                )?;
                conv(
                    span,
                    1,
                    dev,
                    &lw.vconv,
                    plane(layout.value),
                    &mut ss.conv[1],
                    plane(layout.dynamic_value),
                    0,
                    vcv,
                )?;
                let kcv = span.row_ptr(kcv, kvw);
                let vcv = span.row_ptr(vcv, kvw);
                let kc = kv_write_ptr(&mut ss.kc, &st);
                let vc = kv_write_ptr(&mut ss.vc, &st);
                let packed = ss.kv_format.packed_bits();
                let (key_destination, value_destination, destination_capacity) = if packed.is_some()
                {
                    (kcv, vcv, 0)
                } else {
                    (kc, vc, ss.cap)
                };
                heads_k(
                    dev,
                    0,
                    kcv,
                    None,
                    decimal(a.key_clip.threshold),
                    decimal(a.key_clip.epsilon),
                    false,
                    key_destination,
                    destination_capacity,
                    kvh,
                    dim,
                )?;
                heads_k(
                    dev,
                    1,
                    vcv,
                    None,
                    0.0,
                    decimal(a.value_norm_epsilon),
                    false,
                    value_destination,
                    destination_capacity,
                    kvh,
                    dim,
                )?;

                // ---- attention, output gate, output projection, short convolution, residual
                if let Some((key_bits, value_bits)) = packed {
                    let mut consumed = 0;
                    while consumed < rows {
                        let position = pos0 + consumed as u64;
                        let remaining = rows - consumed;
                        let length = if window == 0 {
                            remaining
                        } else {
                            window_ring::writable_rows(position, window as usize, ss.cap)
                                .min(remaining)
                        };
                        let tile = SessionSpan {
                            first: span.first + consumed,
                            rows: length,
                            position,
                            ..span
                        };
                        dev.launched("memra_ink2g_pack_kv_planes", unsafe {
                            ffi::memra_ink2g_pack_kv_planes(
                                tile.row_ptr(plane(layout.convolved_key), kvw) as *const f32,
                                tile.row_ptr(plane(layout.convolved_value), kvw) as *const f32,
                                kc as *mut u8,
                                vc as *mut u8,
                                a.window.map_or(0, |_| ss.cap as i64),
                                position as i64,
                                posd as *const i64,
                                length as i32,
                                kvw as i32,
                                key_bits,
                                value_bits,
                                dev.sp(),
                            )
                        })?;
                        if let Some(joint) = &mut joint_q8 {
                            joint.views[span.first].keys = kc;
                            joint.views[span.first].values = vc;
                            break;
                        }
                        dev.launched("memra_ink2g_attn_kv_planes_scheduled", unsafe {
                            ffi::memra_ink2g_attn_kv_planes_scheduled(
                                tile.row_ptr(plane(layout.query), qw) as *const f32,
                                tile.row_ptr(plane(layout.relative), heads * rank) as *const f32,
                                dptr(&lw.table, &st) as *const f32,
                                tile.row_ptr(plane(layout.sink), heads) as *const f32,
                                kc as *const u8,
                                vc as *const u8,
                                ss.cap as i64,
                                posd as *const i64,
                                position as i64,
                                window,
                                extent as i32,
                                i32::from(a.relative.beyond_extent == BeyondExtent::Masked),
                                tile.row_ptr(plane(layout.output), qw) as *mut f32,
                                length as i32,
                                heads as i32,
                                kvh as i32,
                                dim as i32,
                                rank as i32,
                                plane(layout.scores) as *mut f64,
                                w.packed_score_words,
                                key_bits,
                                value_bits,
                                dev.exl3_options.attention_value_chunk as i32,
                                i32::from(dev.exl3_options.online_q8_attention),
                                i32::from(dev.exl3_options.integer_q8_scores),
                                i32::from(dev.exl3_options.split_value_signs),
                                i32::from(dev.exl3_options.compact_score_heads),
                                dev.sp(),
                            )
                        })?;
                        consumed += length;
                    }
                } else {
                    dev.launched("memra_ink2g_attn", unsafe {
                        ffi::memra_ink2g_attn_planned(
                            qb as *const f32,
                            rb as *const f32,
                            dptr(&lw.table, &st) as *const f32,
                            span.row_ptr(plane(layout.sink), heads) as *const f32,
                            kc as *const f32,
                            vc as *const f32,
                            ss.cap as i64,
                            posd as *const i64,
                            pos0 as i64,
                            window,
                            extent as i32,
                            i32::from(a.relative.beyond_extent == BeyondExtent::Masked),
                            span.row_ptr(plane(layout.output), qw) as *mut f32,
                            rows as i32,
                            heads as i32,
                            kvh as i32,
                            dim as i32,
                            rank as i32,
                            plane(layout.scores) as *mut f64,
                            w.asc_ld as i64,
                            i32::from(dev.exl3_options.attention_tile_cache),
                            dev.exl3_options.attention_value_chunk as i32,
                            layout.score_words,
                            i32::from(dev.exl3_options.striped_prefill),
                            dev.sp(),
                        )
                    })?;
                }
                if let Some(o) = obs.as_deref_mut()
                    && o.attn_probe(slot)
                {
                    // The probe publishes the whole allocation, including its zero-filled tail.
                    ss.kc
                        .ensure_mapped(ss.kc.len())
                        .map_err(|e| e.to_string())?;
                    ss.vc
                        .ensure_mapped(ss.vc.len())
                        .map_err(|e| e.to_string())?;
                    o.floats(
                        slot,
                        Tap::AttnQ,
                        &dev.down(&w.projection_work, layout.query, rows * qw)?,
                    );
                    o.floats(
                        slot,
                        Tap::AttnRel,
                        &dev.down(&w.projection_work, layout.relative, rows * heads * rank)?,
                    );
                    o.floats(
                        slot,
                        Tap::AttnSink,
                        &dev.down(&w.projection_work, layout.sink, rows * heads)?,
                    );
                    o.floats(
                        slot,
                        Tap::AttnTable,
                        &dev.down(&lw.table, 0, rank * extent)?,
                    );
                    o.floats(
                        slot,
                        Tap::AttnKeys,
                        &ss.kv_format.planes()[0].observe(dev, &ss.kc, ss.cap * kvw)?,
                    );
                    o.floats(
                        slot,
                        Tap::AttnValues,
                        &ss.kv_format.planes()[1].observe(dev, &ss.vc, ss.cap * kvw)?,
                    );
                    o.floats(
                        slot,
                        Tap::AttnOut,
                        &dev.down(&w.projection_work, layout.output, rows * qw)?,
                    );
                }
            }
            if let Some(joint) = joint_q8 {
                dev.launched("memra_ink2g_joint_q8", unsafe {
                    ffi::memra_ink2g_joint_q8(
                        joint.views.as_ptr(),
                        joint.count as i32,
                        plane(layout.query) as *const f32,
                        plane(layout.relative) as *const f32,
                        dptr(&lw.table, &st) as *const f32,
                        plane(layout.sink) as *const f32,
                        i32::from(a.relative.beyond_extent == BeyondExtent::Masked),
                        plane(layout.scores) as *mut f64,
                        w.packed_score_words,
                        plane(layout.output) as *mut f32,
                        dev.sp(),
                    )
                })?;
                dev.joint_q8_layers.set(dev.joint_q8_layers.get() + 1);
            }
            let h_mut = dptr_mut(&mut w.h, &st);
            let mut prof_m0: Option<std::time::Instant> = None;
            let post_graph_key = (visit_idx, rows, span_key);
            let post_replayed = if can_layer_graph {
                if let Some(g) = dev.post_attn_graphs.borrow().get(&post_graph_key) {
                    g.launch()
                        .map_err(|e| format!("post_attn graph launch: {e:?}"))?;
                    if r.starts_block {
                        blocks.push(slot);
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };
            let post_capturing = can_layer_graph && !post_replayed;
            if post_capturing {
                dev.st
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                    .map_err(|e| format!("post_attn begin_capture: {e:?}"))?;
            }
            if !post_replayed {
                dev.launched("memra_ink2g_gate", unsafe {
                    ffi::memra_ink2g_gate(
                        plane(layout.output) as *mut f32,
                        plane(layout.gate) as *const f32,
                        (rows * qw) as i64,
                        dev.sp(),
                    )
                })?;
                let _pwo0 = if dev.prof_enabled {
                    let _ = dev.sync();
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                lw.wo.apply(
                    dev,
                    &mut w.exl,
                    plane(layout.output),
                    dptr_mut(&mut w.mixed, &st),
                    rows,
                    qw,
                    hidden,
                )?;
                if let Some(t0) = _pwo0 {
                    let _ = dev.sync();
                    prof_awo_ns += t0.elapsed().as_nanos() as u64;
                }
                if r.starts_block {
                    // the incoming stream becomes a block; the layer starts a new stream
                    let Work {
                        blocks: pool, h, ..
                    } = &mut *w;
                    let buffer = pool
                        .get_mut(&slot)
                        .ok_or("a block-starting slot without a block buffer")?;
                    dev.copy(buffer, h, rows * hidden)?;
                    blocks.push(slot);
                }
                for &span in spans {
                    let ss = span.state(slot as usize, slots, sessions);
                    conv(
                        span,
                        2,
                        dev,
                        &lw.oconv,
                        dptr(&w.mixed, &st),
                        &mut ss.conv[2],
                        0,
                        if r.starts_block { 0 } else { h_mut },
                        h_mut,
                    )?;
                }
                if let Some(o) = obs.as_deref_mut()
                    && o.wants(Tap::ResidAttn)
                {
                    o.floats(slot, Tap::ResidAttn, &dev.down(&w.h, 0, rows * hidden)?);
                }

                prof_m0 = if let Some(a0) = prof_a0 {
                    let _ = dev.sync();
                    prof_attn_ns += a0.elapsed().as_nanos() as u64;
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                // ---- MLP: mix, controller, norm, routed experts, short convolution, residual
                let states = state_ptrs(w, &blocks);
                Self::mix(
                    dev,
                    &states,
                    &lw.mlp_query,
                    1,
                    mix_eps,
                    &mut w.mixed,
                    rh,
                    rows,
                    hidden,
                    &mut w.dscr,
                )?;
                if has_msg {
                    let lp = program.loop_plan.as_ref().ok_or("message outside a loop")?;
                    let (ctrls, _) = lw
                        .ctrl
                        .as_ref()
                        .ok_or("a message slot without controllers")?;
                    let mixm = dptr_mut(&mut w.mixed, &st);
                    dev.launched("memra_ink2g_controller", unsafe {
                        ffi::memra_ink2g_controller(
                            mixm as *const f32,
                            (dptr(&w.msg, &st) + (3 * rh * 4) as u64) as *const f32,
                            dptr(&ctrls[3].down, &st) as *const c_void,
                            dptr(&ctrls[3].forget, &st) as *const c_void,
                            dptr(&ctrls[3].gain, &st) as *const c_void,
                            decimal(lp.controller_epsilon),
                            mixm as *mut f32,
                            rows as i32,
                            hidden as i32,
                            lp.gate_rank as i32,
                            dptr_mut(&mut w.dscr, &st) as *mut f64,
                            w.dscr.len() as i64,
                            dev.sp(),
                        )
                    })?;
                }
                dev.launched("memra_ink2g_norm", unsafe {
                    ffi::memra_ink2g_norm(
                        dptr(&w.mixed, &st) as *const f32,
                        dptr(&lw.mlp_norm, &st) as *const f32,
                        rms(&layer.pre_mlp_norm)?,
                        dptr_mut(&mut w.normalized, &st) as *mut f32,
                        rows as i32,
                        hidden as i32,
                        dev.sp(),
                    )
                })?;
                if let Some(o) = obs.as_deref_mut() {
                    if let Some(forced) = o.forced_moe_in(slot, rows) {
                        if forced.len() != rows * hidden {
                            return Err("a forced MoE input of the wrong size".into());
                        }
                        dev.put(&forced, &mut w.normalized)?;
                    }
                    if o.wants(Tap::MoeIn) {
                        o.floats(
                            slot,
                            Tap::MoeIn,
                            &dev.down(&w.normalized, 0, rows * hidden)?,
                        );
                    }
                }
                if let Some(m0) = prof_m0 {
                    let _ = dev.sync();
                    prof_mpre_ns += m0.elapsed().as_nanos() as u64;
                }
            }
            if post_capturing {
                let graph = dev.st
                    .end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
                    .map_err(|e| format!("post_attn end_capture: {e:?}"))?
                    .ok_or("empty post_attn graph")?;
                graph
                    .launch()
                    .map_err(|e| format!("post_attn first launch: {e:?}"))?;
                dev.post_attn_graphs
                    .borrow_mut()
                    .insert(post_graph_key, graph);
            }
            let mode = program.numerics.experts[info.physical_layer as usize].activation;
            if pregate_on && rows == 1 && visit_idx + 1 < visits.len() {
                // Measurement only: run the next layer's router on this layer's MLP input.
                let next_info = visits[visit_idx + 1];
                let next_slot = next_info.slot;
                if let Ok(next_m) = moe_of(&plan.layers[next_slot as usize]) {
                    let experts = next_m.expert_count as usize;
                    // SAFETY: a different element of the layer list than lw; read-only router weights.
                    let next_lw =
                        unsafe { &*pregate_layers.add(next_info.physical_layer as usize) };
                    if next_info.physical_layer != info.physical_layer {
                        let mut logits = dev.zeros::<f32>(experts)?;
                        next_lw.router_w.apply(
                            dev,
                            &mut w.exl,
                            dptr(&w.normalized, &st),
                            dptr_mut(&mut logits, &st),
                            1,
                            hidden,
                            experts,
                        )?;
                        let host = dev.down(&logits, 0, experts)?;
                        let bias = match &next_lw.router_b {
                            Some(b) => dev.down(b, 0, experts)?,
                            None => vec![0.0; experts],
                        };
                        let mut order: Vec<u32> = (0..experts as u32).collect();
                        order.sort_by(|&a, &b| {
                            let sa = 1.0 / (1.0 + (-host[a as usize]).exp()) + bias[a as usize];
                            let sb = 1.0 / (1.0 + (-host[b as usize]).exp()) + bias[b as usize];
                            sb.total_cmp(&sa)
                        });
                        order.truncate(16);
                        dev.pregate_pred.borrow_mut().insert(next_slot, order);
                    }
                }
            }
            Self::experts(
                dev, w, lw, m, program, mode, red, rows, hidden, slot, &mut obs,
            )?;
            let _pmc0 = if dev.prof_enabled {
                let _ = dev.sync();
                Some(std::time::Instant::now())
            } else {
                None
            };
            if let Some(o) = obs.as_deref_mut()
                && o.wants(Tap::MoeOut)
            {
                o.floats(slot, Tap::MoeOut, &dev.down(&w.mixed, 0, rows * hidden)?);
            }
            for &span in spans {
                let ss = span.state(slot as usize, slots, sessions);
                conv(
                    span,
                    3,
                    dev,
                    &lw.mconv,
                    dptr(&w.mixed, &st),
                    &mut ss.conv[3],
                    0,
                    h_mut,
                    h_mut,
                )?;
            }
            if let Some(o) = obs.as_deref_mut()
                && o.wants(Tap::ResidFfn)
            {
                o.floats(slot, Tap::ResidFfn, &dev.down(&w.h, 0, rows * hidden)?);
            }
            if *fail_after_slot == Some(slot) {
                *fail_after_slot = None;
                if red.commit_on_error {
                    // the red arm: the histories this call wrote become the committed ones
                    *parity = 1 - *parity;
                }
                return Err(format!("injected failure after slot {slot}"));
            }
            if let Some(mc0) = _pmc0 {
                let _ = dev.sync();
                prof_mconv_ns += mc0.elapsed().as_nanos() as u64;
            }
            if let Some(m0) = prof_m0 {
                let _ = dev.sync();
                prof_mlp_ns += m0.elapsed().as_nanos() as u64;
            }
        }
        let prof_h0 = if dev.prof_enabled {
            Some(std::time::Instant::now())
        } else {
            None
        };

        // ---- head: output mix, norm, unembed over the kept rows, softcap
        let last = plan.layers.last().ok_or("an empty plan")?;
        let mix_eps = decimal(residual_of(last)?.epsilon);
        let mut states: Vec<u64> = blocks.iter().map(|b| dptr(&w.blocks[b], &st)).collect();
        states.push(dptr(&w.h, &st));
        Self::mix(
            dev,
            &states,
            out_query,
            1,
            mix_eps,
            &mut w.mixed,
            rh,
            rows,
            hidden,
            &mut w.dscr,
        )?;
        dev.launched("memra_ink2g_norm", unsafe {
            ffi::memra_ink2g_norm(
                dptr(&w.mixed, &st) as *const f32,
                dptr(out_norm, &st) as *const f32,
                rms(&plan.output_norm)?,
                dptr_mut(&mut w.normalized, &st) as *mut f32,
                rows as i32,
                hidden as i32,
                dev.sp(),
            )
        })?;
        if let Some(values) = features
            && let Some(index) = program
                .drafter
                .taps
                .iter()
                .position(|tap| *tap == memra_gguf::model_plan::DrafterTap::FinalNorm)
        {
            values[index] = dev.down(&w.normalized, 0, rows * hidden)?;
        }
        let mut out = CallOut {
            argmax: Vec::new(),
            logits: Vec::new(),
        };
        for range in head_ranges(rows, head, selected_heads) {
            let mut at = range.start;
            while at < range.end {
                let n = HEAD_ROWS.min(range.end - at);
                let shared = n * keep > w.logits.len();
                let logits = if shared {
                    &mut w.projection_work
                } else {
                    &mut w.logits
                };
                unembed.apply(
                    dev,
                    &mut w.exl,
                    dptr(&w.normalized, &st) + (at * hidden * 4) as u64,
                    dptr_mut(logits, &st),
                    n,
                    hidden,
                    keep,
                )?;
                dev.launches.set(dev.launches.get() + 1); // softcap and argmax are two launches
                dev.launched("memra_ink2g_head", unsafe {
                    ffi::memra_ink2g_head(
                        dptr_mut(logits, &st) as *mut f32,
                        softcap,
                        dptr_mut(&mut w.best, &st) as *mut u32,
                        n as i32,
                        keep as i32,
                        dev.sp(),
                    )
                })?;
                if !capture {
                    out.argmax.extend(dev.down(&w.best, 0, n)?);
                }
                if head == Head::All {
                    out.logits.extend(dev.down(logits, 0, n * keep)?);
                }
                if shared {
                    // last_logits exposes row zero of the last evaluated head tile.
                    dev.copy(&mut w.logits, &w.projection_work, keep)?;
                }
                at += n;
            }
        }
        // A batch of intermediate prompt spans has no head download to wait for
        // CUDA completion. Surface errors before advancing either session.
        if selected_heads.is_some_and(<[usize]>::is_empty) {
            dev.sync()?;
        }
        if let Some(h0) = prof_h0 {
            let _ = dev.sync();
            let head_ms = h0.elapsed().as_secs_f64() * 1e3;
            let attn_ms = prof_attn_ns as f64 / 1e6;
            let mlp_ms = prof_mlp_ns as f64 / 1e6;
            let h2d_ms = dev.prof_h2d_ns.get() as f64 / 1e6;
            let total_ms = prof_step_t0.elapsed().as_secs_f64() * 1e3;
            let gu_ms = dev.prof_gu_ns.get() as f64 / 1e6;
            let dn_ms = dev.prof_dn_ns.get() as f64 / 1e6;
            let moe_gpu = (mlp_ms - h2d_ms).max(0.0);
            let _other_ms = (moe_gpu - gu_ms - dn_ms).max(0.0);
            let aqkv_ms = prof_aqkv_ns as f64 / 1e6;
            let awo_ms = prof_awo_ns as f64 / 1e6;
            let arest_ms = (attn_ms - aqkv_ms - awo_ms).max(0.0);
            let mpre_ms = prof_mpre_ns as f64 / 1e6;
            let mconv_ms = prof_mconv_ns as f64 / 1e6;
            let mexp_other = (moe_gpu - gu_ms - dn_ms - mpre_ms - mconv_ms).max(0.0);
            let eroute_ms = dev.prof_eroute_ns.get() as f64 / 1e6;
            let ed2h_ms = dev.prof_ed2h_ns.get() as f64 / 1e6;
            let eswiglu_ms = dev.prof_eswiglu_ns.get() as f64 / 1e6;
            let erest_ms = (mexp_other - eroute_ms - ed2h_ms - eswiglu_ms).max(0.0);
            eprintln!(
                "PROF rows={rows} total={total_ms:.2}ms attn={attn_ms:.2}ms(qkv={aqkv_ms:.2} wo={awo_ms:.2} rest={arest_ms:.2}) h2d={h2d_ms:.2}ms moe_gpu={moe_gpu:.2}ms(mpre={mpre_ms:.2} rt={eroute_ms:.2} d2h={ed2h_ms:.2} gu={gu_ms:.2} act={eswiglu_ms:.2} dn={dn_ms:.2} erest={erest_ms:.2} mconv={mconv_ms:.2}) head={head_ms:.2}ms"
            );
        }
        // the call succeeded: commit the position and the conv histories it wrote
        if !capture {
            for span in spans {
                if let Some(id) = span.saved {
                    let state = sessions[id].as_mut().expect("validated inactive session");
                    state.position += span.rows as u64;
                    state.parity = 1 - state.parity;
                } else {
                    *position += span.rows as u64;
                    *parity = 1 - *parity;
                }
            }
        }
        Ok(out)
    }

    /// The routed experts of `rows` rows: `w.normalized` in, `w.mixed` out.
    #[allow(clippy::too_many_arguments)] // allow: the layer, its plan and the call's rows
    fn experts(
        dev: &Dev,
        w: &mut Work,
        lw: &mut LayerW<'_>,
        m: &MoeMlpPlan,
        program: &Inkling2Plan,
        mode: ExpertActivationMode,
        red: RedArms,
        rows: usize,
        hidden: usize,
        slot: u32,
        obs: &mut Option<&mut (dyn Observer + '_)>,
    ) -> Result<(), String> {
        let st = dev.st.clone();
        let experts = m.expert_count as usize;
        let top_k = m.experts_per_token as usize;
        let width = m.expert_intermediate_size as usize;
        let pairs = rows * top_k;
        let RouterPlan::Sigmoid { scaling_factor, .. } = m.router else {
            return Err("a router other than normalized sigmoid".into());
        };
        let ActivationPlan::SwiGluSoftcapped { gate_cap, up_cap } = m.activation else {
            return Err("an activation other than softcapped SwiGLU".into());
        };
        let route_rows = |w: &mut Work, start: usize, count: usize| -> Result<(), String> {
            if dev.host_router_threads != 0 {
                if (start, count, hidden, experts) != (0, 8, 4608, 384) {
                    return Err("host router projection geometry changed".into());
                }
                dev.host_router.project(
                    dev,
                    &lw.host_router,
                    &w.normalized,
                    &mut w.projection_work,
                    dev.host_router_threads,
                )?;
            } else {
                lw.router_w.apply(
                    dev,
                    &mut w.exl,
                    dptr(&w.normalized, &st) + (start * hidden * 4) as u64,
                    dptr_mut(&mut w.projection_work, &st),
                    count,
                    hidden,
                    experts,
                )?;
            }
            dev.launched("memra_ink2g_route", unsafe {
                ffi::memra_ink2g_route_ex(
                    dptr(&w.projection_work, &st) as *const f32,
                    lw.router_b
                        .as_ref()
                        .map_or(std::ptr::null(), |b| dptr(b, &st) as *const f32),
                    decimal(scaling_factor),
                    top_k as i32,
                    i32::from(red.ties_high),
                    (dptr_mut(&mut w.ids, &st) + (start * top_k * 4) as u64) as *mut u32,
                    (dptr_mut(&mut w.wts, &st) + (start * top_k * 4) as u64) as *mut f32,
                    (dptr_mut(&mut w.margin, &st) + (start * 4) as u64) as *mut f32,
                    count as i32,
                    experts as i32,
                    i32::from(dev.exl3_options.router_shortlist),
                    dev.sp(),
                )
            })
        };
        let mut host_ids = None;
        let mut early_bank = None;
        if dev.wave_transfer_mode == wave_transfer::Mode::FirstFour
            && rows == 8
            && obs.is_none()
            && let LayerExperts::Paged(cache) = &mut lw.experts
            && let Some(stage) = w.exl.as_ref().and_then(|s| s.shared_upload.as_ref())
            && cache.can_stage_quartet(stage.len(), top_k)
        {
            let streams = dev
                .wave_transfer_streams
                .as_ref()
                .ok_or("missing quartet upload stream")?;
            let mut reads = streams
                .quartet_reads(4 * top_k)
                .map_err(|e| format!("allocate quartet route readbacks: {e:?}"))?;
            // Queue both routers and both ID copies before waiting on the first quartet's event.
            for (quartet, buffer) in reads.iter_mut().enumerate() {
                let row = quartet * 4;
                route_rows(w, row, 4)?;
                let source = w
                    .ids
                    .try_slice(row * top_k..(row + 4) * top_k)
                    .ok_or("quartet ID range")?;
                st.memcpy_dtoh(&source, buffer)
                    .map_err(|e| format!("read quartet routes: {e:?}"))?;
            }
            // This event also orders the upload after the previous layer's last slab consumer.
            let mut ids = reads[0]
                .as_slice()
                .map_err(|e| format!("wait for first quartet routes: {e:?}"))?
                .to_vec();
            let stage = w
                .exl
                .as_mut()
                .and_then(|s| s.shared_upload.as_mut())
                .ok_or("missing quartet slab")?;
            let staged = cache.stage_quartet(dev, &streams.upload, &ids, stage);
            // Join even a partial submission before any return can permit reuse of the slab.
            if let Err(err) = streams.before_compute(&st) {
                streams
                    .upload
                    .synchronize()
                    .map_err(|e| format!("drain quartet uploads: {e:?}"))?;
                return Err(format!("join quartet uploads: {err:?}"));
            }
            early_bank = Some(staged?);
            ids.extend_from_slice(
                reads[1]
                    .as_slice()
                    .map_err(|e| format!("wait for second quartet routes: {e:?}"))?,
            );
            host_ids = Some(ids);
            dev.round_trips.set(dev.round_trips.get() + 2);
            dev.first_four_layers.set(dev.first_four_layers.get() + 1);
        } else {
            let _pr0 = if dev.prof_enabled {
                let _ = dev.sync();
                Some(std::time::Instant::now())
            } else {
                None
            };
            route_rows(w, 0, rows)?;
            if let Some(t0) = _pr0 {
                let _ = dev.sync();
                dev.prof_eroute_ns
                    .set(dev.prof_eroute_ns.get() + t0.elapsed().as_nanos() as u64);
            }
        }
        // The picks leave the device only when a caller reads them or the call holds several rows
        // (the expert tiles of a chunk are grouped on the host).
        if let Some(o) = obs.as_deref_mut() {
            let ids = dev.down(&w.ids, 0, pairs)?;
            o.picks(slot, &ids);
            if o.wants(Tap::RouteWeights) {
                o.floats(slot, Tap::RouteWeights, &dev.down(&w.wts, 0, pairs)?);
            }
            if o.wants(Tap::RouteMargin) {
                o.floats(slot, Tap::RouteMargin, &dev.down(&w.margin, 0, rows)?);
            }
            host_ids = Some(ids);
            if let Some((ids, wts)) = o.forced(slot, rows) {
                if ids.len() != pairs
                    || wts.len() != pairs
                    || ids.iter().any(|e| *e as usize >= experts)
                {
                    return Err("forced picks of the wrong shape".into());
                }
                dev.put(&ids, &mut w.ids)?;
                dev.put(&wts, &mut w.wts)?;
                host_ids = Some(ids);
            }
        }
        let needs_host_picks = match &lw.experts {
            LayerExperts::Original(..) => rows > 1,
            LayerExperts::Paged(cache) => {
                cache.table.is_none() && !(rows <= 8 && cache.zc_table.is_some())
            }
        };
        if needs_host_picks && host_ids.is_none() {
            dev.round_trips.set(dev.round_trips.get() + 1);
            let _pd0 = if dev.prof_enabled {
                Some(std::time::Instant::now())
            } else {
                None
            };
            host_ids = Some(dev.down(&w.ids, 0, pairs)?);
            if let Some(t0) = _pd0 {
                dev.prof_ed2h_ns
                    .set(dev.prof_ed2h_ns.get() + t0.elapsed().as_nanos() as u64);
            }
        }
        if rows == 1
            && let Some(pred) = dev.pregate_pred.borrow_mut().remove(&slot)
        {
            let actual = match &host_ids {
                Some(ids) => ids.clone(),
                None => dev.down(&w.ids, 0, pairs)?,
            };
            let h8 = actual
                .iter()
                .filter(|e| pred[..8.min(pred.len())].contains(e))
                .count();
            let h16 = actual.iter().filter(|e| pred.contains(e)).count();
            dev.pregate_hits8.set(dev.pregate_hits8.get() + h8 as u64);
            dev.pregate_hits16
                .set(dev.pregate_hits16.get() + h16 as u64);
            dev.pregate_total
                .set(dev.pregate_total.get() + actual.len() as u64);
        }
        let (w13, w2) = match &mut lw.experts {
            LayerExperts::Original(w13, w2) => (w13, w2),
            LayerExperts::Paged(cache) => {
                let result = cache.forward(
                    dev,
                    w,
                    host_ids.as_deref(),
                    rows,
                    top_k,
                    hidden,
                    width,
                    (gate_cap, up_cap),
                    program.numerics.routed_weight_before_down,
                    early_bank.as_ref(),
                );
                return result;
            }
        };
        match mode {
            ExpertActivationMode::Float => {
                // BRING-UP: the stored expert bytes on f32 inputs.
                let ntiles = match (&host_ids, rows) {
                    (Some(ids), r) if r > 1 => {
                        let words = unsafe { ffi::memra_ink2g_tile_words() } as usize;
                        let (table, n) = tiles_table(ids, words);
                        dev.put(&table, &mut w.tiles)?;
                        n
                    }
                    _ => {
                        dev.launched("memra_ink2g_tiles", unsafe {
                            ffi::memra_ink2g_tiles(
                                dptr(&w.ids, &st) as *const u32,
                                dptr_mut(&mut w.tiles, &st) as *mut u32,
                                pairs as i32,
                                dev.sp(),
                            )
                        })?;
                        pairs
                    }
                };
                let before = program.numerics.routed_weight_before_down;
                Self::gemm_bank(
                    dev,
                    &w.normalized,
                    w13,
                    &w.tiles,
                    ntiles,
                    top_k,
                    rows == 1,
                    &mut w.gu,
                    red.dequant_bf16,
                )?;
                dev.launched("memra_ink2g_swiglu", unsafe {
                    ffi::memra_ink2g_swiglu(
                        dptr(&w.gu, &st) as *const f32,
                        if before {
                            dptr(&w.wts, &st) as *const f32
                        } else {
                            std::ptr::null()
                        },
                        decimal(gate_cap),
                        decimal(up_cap),
                        dptr_mut(&mut w.act, &st) as *mut f32,
                        pairs as i32,
                        width as i32,
                        dev.sp(),
                    )
                })?;
                Self::gemm_bank(
                    dev,
                    &w.act,
                    w2,
                    &w.tiles,
                    ntiles,
                    1,
                    rows == 1,
                    &mut w.projection_work,
                    red.dequant_bf16,
                )?;
                dev.launched("memra_ink2g_sum", unsafe {
                    ffi::memra_ink2g_sum(
                        dptr(&w.projection_work, &st) as *const f32,
                        if before {
                            std::ptr::null()
                        } else {
                            dptr(&w.wts, &st) as *const f32
                        },
                        dptr_mut(&mut w.mixed, &st) as *mut f32,
                        rows as i32,
                        top_k as i32,
                        hidden as i32,
                        dev.sp(),
                    )
                })
            }
            ExpertActivationMode::Declared => declared_experts(
                dev,
                &mut w.dq,
                &w.normalized,
                &w.ids,
                &w.wts,
                host_ids.as_deref(),
                w13,
                w2,
                (rows, top_k, hidden, width),
                (gate_cap, up_cap),
                DeclaredRed::default(),
                &mut w.mixed,
            ),
        }
    }

    /// The logits row of the last call's last head row (after the softcap), read back for checks.
    pub fn last_logits(&self) -> Result<Vec<f32>, String> {
        self.dev.down(&self.w.logits, 0, self.keep)
    }

    /// A request in chunks of at most `self.chunk` rows.
    pub fn call(
        &mut self,
        tokens: &[u32],
        head: Head,
        mut obs: Option<&mut (dyn Observer + '_)>,
    ) -> Result<CallOut, String> {
        let mut out = CallOut {
            argmax: Vec::new(),
            logits: Vec::new(),
        };
        let chunks: Vec<&[u32]> = tokens.chunks(self.chunk).collect();
        let count = chunks.len();
        for (i, chunk) in chunks.into_iter().enumerate() {
            let last = i + 1 == count;
            if head == Head::LastArgmax && !last {
                self.forward(chunk, Head::None, obs.as_deref_mut())?;
                continue;
            }
            let part = self.forward(chunk, head, obs.as_deref_mut())?;
            out.argmax.extend(part.argmax);
            out.logits.extend(part.logits);
        }
        Ok(out)
    }
}

/// Buffers of the declared expert program for up to `pairs` routed pairs.
struct DeclaredWork {
    xb16: CudaSlice<u8>,
    groups: CudaSlice<u32>,
    aq_v: CudaSlice<u8>,
    aq_s: CudaSlice<u8>,
    aq_a: CudaSlice<f32>,
    gu16: CudaSlice<u8>,
    dn16: CudaSlice<u8>,
    /// Red-arm buffers (the gate only): the pair -> token row list and unit routing weights.
    grows: Option<CudaSlice<u32>>,
    ones: Option<CudaSlice<f32>>,
    /// SiTU's factor tables (memra_reference::inkling2_actquant::situ_tables) for the caps they
    /// were built for, uploaded on the first declared layer.
    situ: Option<SituOnDevice>,
}

/// SiTU's tables on the device: the caps' bits, then the gate and up factor tables.
type SituOnDevice = ((u32, u32), CudaSlice<f64>, CudaSlice<f64>);

/// Wrong declared programs the gate must tell apart from the right one (fault injection).
#[derive(Debug, Clone, Copy, Default)]
struct DeclaredRed {
    /// The routing weight multiplies the bf16 down rows instead of the SiTU input of the down
    /// projection's quantizer.
    weight_after_down: bool,
    /// The token row is quantized once, at the token's index, and the GEMM reads the pair's
    /// index (the route's program before memra#1397's fix).
    token_rows: bool,
}

impl DeclaredWork {
    /// The buffers the red arms read.
    fn with_red(mut self, dev: &Dev, pairs: usize, top_k: usize) -> Result<Self, String> {
        let rows: Vec<u32> = (0..pairs).map(|p| (p / top_k) as u32).collect();
        self.grows = Some(dev.up(&rows)?);
        self.ones = Some(dev.up(&vec![1f32; pairs])?);
        Ok(self)
    }

    /// `pairs == 0`: a route with no declared layer holds placeholders.
    fn alloc(dev: &Dev, pairs: usize, hidden: usize, max_f: usize) -> Result<Self, String> {
        let p = pairs.max(1);
        let widest = hidden.max(max_f);
        Ok(Self {
            xb16: dev.zeros(p * hidden * 2)?,
            // one-row groups (decode) or up to 32 rows a group plus one partial group an expert
            groups: dev.zeros((p * GROUP_WORDS).max((p + 129) * 34))?,
            aq_v: dev.zeros(p * widest)?,
            aq_s: dev.zeros(p * widest / 16)?,
            aq_a: dev.zeros(p)?,
            gu16: dev.zeros(p * 2 * max_f * 2)?,
            dn16: dev.zeros(p * hidden * 2)?,
            grows: None,
            ones: None,
            situ: None,
        })
    }
}

/// The declared expert program of one layer (memra_reference::inkling2_actquant::expert_block_*):
/// the MoE input `mn` rounded to bf16, quantized once per routed pair, the gate/up GEMM, SiTU
/// times the routing weight and its quantization, the down GEMM, and the bf16 rows summed in rank
/// order into `out`. `ids` / `wts` are the router's picks on the device; `host_ids` (a call of
/// several rows) groups the pairs by expert on the host, else every pair is its own group.
/// `shape` is (rows, top_k, hidden, width).
#[allow(clippy::too_many_arguments)]
fn declared_experts(
    dev: &Dev,
    dq: &mut DeclaredWork,
    mn: &CudaSlice<f32>,
    ids: &CudaSlice<u32>,
    wts: &CudaSlice<f32>,
    host_ids: Option<&[u32]>,
    w13: &Bank,
    w2: &Bank,
    shape: (usize, usize, usize, usize),
    caps: (f32, f32),
    red: DeclaredRed,
    out: &mut CudaSlice<f32>,
) -> Result<(), String> {
    let st = dev.st.clone();
    let (rows, top_k, hidden, width) = shape;
    let pairs = rows * top_k;
    let red_rows = if red.token_rows {
        dptr(
            dq.grows
                .as_ref()
                .ok_or("the token-rows red arm needs its buffers")?,
            &st,
        )
    } else {
        0
    };
    let gamma_in = if red.weight_after_down {
        dptr(
            dq.ones
                .as_ref()
                .ok_or("the weight-after-down red arm needs its buffers")?,
            &st,
        )
    } else {
        dptr(wts, &st)
    };
    if w13.fmt != w2.fmt || w13.k != hidden || w13.n != 2 * width || w2.k != width || w2.n != hidden
    {
        return Err("declared experts: bank shapes disagree with the layer".into());
    }
    let kind = if w13.fmt == FMT_NVFP4 { 0 } else { 1 };
    let key = (caps.0.to_bits(), caps.1.to_bits());
    if dq.situ.as_ref().is_none_or(|(k, _, _)| *k != key) {
        let t = memra_reference::inkling2_actquant::situ_tables(caps.0, caps.1);
        dq.situ = Some((key, dev.up(&t.gate)?, dev.up(&t.up)?));
    }
    let (tg, tu) = {
        let (_, g, u) = dq.situ.as_ref().ok_or("SiTU tables")?;
        (dptr(g, &st), dptr(u, &st))
    };
    dev.launched("memra_ink2g_to_bf16", unsafe {
        ffi::memra_ink2g_to_bf16(
            dptr(mn, &st) as *const f32,
            dptr_mut(&mut dq.xb16, &st) as *mut c_void,
            rows as i32,
            hidden as i32,
            1,
            dev.sp(),
        )
    })?;
    // a chunk of several rows groups up to 32 (W4A4) or 16 (W8A8) routed rows of one expert, so the
    // expert's weights stream once per group; each output's MMA sequence is the same at any width
    let nb: usize = if host_ids.is_some() && rows > 1 {
        if kind == 0 { 4 } else { 2 }
    } else {
        1
    };
    let ngroups = match host_ids {
        Some(ids) if rows > 1 => {
            let (table, n) = tiles_table(ids, 2 + 8 * nb);
            dev.put(&table, &mut dq.groups)?;
            n
        }
        _ => {
            dev.launched("memra_ink2g_groups", unsafe {
                ffi::memra_ink2g_groups(
                    dptr(ids, &st) as *const u32,
                    dptr_mut(&mut dq.groups, &st) as *mut u32,
                    pairs as i32,
                    dev.sp(),
                )
            })?;
            pairs
        }
    };
    // The MoE input is quantized once per token (one block a row); the gate/up GEMM reads row
    // pair / top_k for each routed pair. The SiTU input holds a row per pair (the pair's gate/up row),
    // one block a pair. The quantizer writes the row it reads.
    // The token-rows red arm keeps the #1397 bug's shape: one block a pair selecting token rows, and
    // the gate/up GEMM reading pair rows.
    let quantize = |dq: &mut DeclaredWork, situ: bool, k: usize| -> Result<(), String> {
        let (x, gamma, sel) = if situ {
            (dptr(&dq.gu16, &st), gamma_in, 0)
        } else {
            (dptr(&dq.xb16, &st), 0, red_rows)
        };
        dev.launched("memra_ink2_actq", unsafe {
            ffi::memra_ink2_actq(
                kind,
                i32::from(situ),
                x as *const c_void,
                gamma as *const f32,
                sel as *const u32,
                (if situ || red.token_rows { pairs } else { rows }) as i32,
                dptr_mut(&mut dq.aq_v, &st) as *mut c_void,
                dptr_mut(&mut dq.aq_s, &st) as *mut c_void,
                dptr_mut(&mut dq.aq_a, &st) as *mut f32,
                std::ptr::null_mut(),
                k as i32,
                tg as *const f64,
                tu as *const f64,
                dev.sp(),
            )
        })
    };
    let gemm = |dq: &mut DeclaredWork, bank: &Bank, to_gu: bool| -> Result<(), String> {
        let out = if to_gu {
            dptr_mut(&mut dq.gu16, &st)
        } else {
            dptr_mut(&mut dq.dn16, &st)
        };
        dev.launched("memra_ink2_expert_gemm", unsafe {
            ffi::memra_ink2_expert_gemm_x(
                kind,
                nb as i32,
                dptr(&dq.aq_v, &st) as *const c_void,
                dptr(&dq.aq_s, &st) as *const c_void,
                dptr(&dq.aq_a, &st) as *const f32,
                dptr(&bank.data, &st) as *const c_void,
                dptr(&bank.scales, &st) as *const c_void,
                dptr(&bank.amax, &st) as *const f32,
                bank.denom,
                dptr(&dq.groups, &st) as *const u32,
                ngroups as i32,
                (if to_gu && !red.token_rows { top_k } else { 1 }) as i32,
                out as *mut c_void,
                std::ptr::null_mut(),
                bank.n as i32,
                bank.k as i32,
                0,
                dev.sp(),
            )
        })
    };
    quantize(dq, false, hidden)?;
    gemm(dq, w13, true)?;
    quantize(dq, true, width)?;
    gemm(dq, w2, false)?;
    dev.launched("memra_ink2g_sum_bf16", unsafe {
        ffi::memra_ink2g_sum_bf16(
            dptr(&dq.dn16, &st) as *const c_void,
            if red.weight_after_down {
                dptr(wts, &st) as *const f32
            } else {
                std::ptr::null()
            },
            dptr_mut(out, &st) as *mut f32,
            rows as i32,
            top_k as i32,
            hidden as i32,
            dev.sp(),
        )
    })
}

// ---- kernel gate ---------------------------------------------------------------------------------
// Every kernel of cu/inkling2_gpu.cu against the f64 reference operation of the same role
// (memra_reference::inkling2::ops) on seeded data, plus the properties the route leans on: a row's
// bits do not depend on the rows beside it, state carried across calls equals one call, and each
// red arm is a different function.

/// Expert tiles of a chunk: `{expert, count, pair[..]}` records of `words` u32, pairs grouped by expert.
fn tiles_table(ids: &[u32], words: usize) -> (Vec<u32>, usize) {
    let mut by: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (pair, expert) in ids.iter().enumerate() {
        by.entry(*expert).or_default().push(pair as u32);
    }
    let mut table = Vec::new();
    let mut n = 0;
    for (expert, list) in by {
        for chunk in list.chunks(words - 2) {
            table.push(expert);
            table.push(chunk.len() as u32);
            table.extend_from_slice(chunk);
            table.extend(std::iter::repeat_n(0u32, words - 2 - chunk.len()));
            n += 1;
        }
    }
    (table, n)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn gauss(&mut self, scale: f32) -> f32 {
        ((0..6).map(|_| self.unit()).sum::<f32>() - 3.0) * scale * 1.4
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.gauss(scale)).collect()
    }
    /// Values a BF16 tensor can hold.
    fn bf16(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| memra_reference::inkling2_actquant::bf16(self.gauss(scale)))
            .collect()
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n + 8);
        while v.len() < n {
            v.extend_from_slice(&self.next().to_le_bytes());
        }
        v.truncate(n);
        v
    }
}

fn bf16_bytes(x: &[f32]) -> Vec<u8> {
    x.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn wide(x: &[f32]) -> Vec<f64> {
    x.iter().map(|v| f64::from(*v)).collect()
}

/// Largest `|got - want| / (|want| + floor)`.
fn worst_rel(got: &[f32], want: &[f64], floor: f64) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (f64::from(*g) - w).abs() / (w.abs() + floor))
        .fold(0.0, f64::max)
}

fn bits_differ(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

/// The gate's cells: lines to print and the number that failed.
pub fn ink2g_gate(dev: &Dev) -> Result<(Vec<String>, usize), String> {
    use memra_reference::inkling2::ops;
    dev.bind()?;
    let st = dev.st.clone();
    let mut lines = Vec::new();
    let mut fails = 0usize;
    let mut verdict = |ok: bool, line: String| {
        if !ok {
            fails += 1;
        }
        lines.push(format!("{line} {}", if ok { "OK" } else { "FAIL" }));
    };
    let mut rng = Rng(0x1234_5678_9abc_def1);
    // a result that rounds an f64 value once to f32
    const ROUND: f64 = 1.2e-7;

    // ---- BF16 GEMM
    {
        let (m, n, k) = (70usize, 200usize, 320usize);
        let wv = rng.bf16(n * k, 0.05);
        let x = rng.vec(m * k, 1.0);
        let (wd, xd) = (dev.up(&bf16_bytes(&wv))?, dev.up(&x)?);
        let mut y = dev.zeros::<f32>(m * n)?;
        Route::gemm_bf16(dev, &xd, 0, &wd, &mut y, m, n, k)?;
        let got = dev.down(&y, 0, m * n)?;
        let mut ratio = 0f64;
        for r in 0..m {
            let xr = wide(&x[r * k..(r + 1) * k]);
            for o in 0..n {
                let (mut exact, mut mag) = (0f64, 0f64);
                for i in 0..k {
                    let p = f64::from(wv[o * k + i]) * xr[i];
                    exact += p;
                    mag += p.abs();
                }
                ratio = ratio.max((f64::from(got[r * n + o]) - exact).abs() / mag.max(1e-300));
            }
        }
        let mut alone = 0usize;
        for r in [0usize, 13, 63, 64, 69] {
            let mut one = dev.zeros::<f32>(n)?;
            Route::gemm_bf16(dev, &xd, r * k, &wd, &mut one, 1, n, k)?;
            alone += bits_differ(&dev.down(&one, 0, n)?, &got[r * n..(r + 1) * n]);
        }
        let bound = k as f64 * 2f64.powi(-23);
        verdict(
            ratio <= bound && alone == 0,
            format!(
                "ink2g-gemm-bf16 [m={m} n={n} k={k}] max|err|/sum|p|={ratio:.3e} (bound {bound:.3e}); rows alone (decode GEMV) vs in the call (tile GEMM) bit-differ={alone}"
            ),
        );
    }

    // ---- the prefill GEMM over BF16 weights against the #1397 tile GEMM, at route shapes and tails
    for (m, n, k) in [
        (70usize, 200usize, 320usize),
        (300, 520, 2304),
        (512, 3072, 2304),
        (129, 2304, 3072),
        (26, 384, 2304),
    ] {
        let wv = rng.bf16(n * k, 0.05);
        let x = rng.vec(m * k, 1.0);
        let (wd, xd) = (dev.up(&bf16_bytes(&wv))?, dev.up(&x)?);
        let mut y = dev.zeros::<f32>(m * n)?;
        Route::gemm_bf16(dev, &xd, 0, &wd, &mut y, m, n, k)?;
        let mut v0 = dev.zeros::<f32>(m * n)?;
        dev.launched("memra_ink2g_gemm_tile_v0", unsafe {
            ffi::memra_ink2g_gemm_tile_v0(
                dptr(&xd, &st) as *const c_void,
                k as i64,
                dptr(&wd, &st) as *const c_void,
                dptr_mut(&mut v0, &st) as *mut c_void,
                n as i64,
                m as i32,
                n as i32,
                k as i32,
                dev.sp(),
            )
        })?;
        let differ = bits_differ(&dev.down(&y, 0, m * n)?, &dev.down(&v0, 0, m * n)?);
        verdict(
            differ == 0,
            format!(
                "ink2g-sgemm-bf16 [m={m} n={n} k={k}] the prefill GEMM vs the #1397 tile GEMM bit-differ={differ}"
            ),
        );
    }

    // ---- the decode GEMV at the route's shapes, several jobs a launch, against the tile GEMM
    for (k, ns) in [
        (
            2304usize,
            vec![3072usize, 384, 24, 3072, 1024, 1024, 64, 64],
        ),
        (3072, vec![2304]),
        (2304, vec![128, 77]),
        (4096, vec![130]),
        (4608, vec![48, 64, 64]),
        (4624, vec![48, 64]),
        (6144, vec![7, 8, 9, 33]),
        (6160, vec![31, 65]),
        (320, vec![200, 33]),
    ] {
        let mut differ = 0usize;
        let mut keep = Vec::new();
        for (i, &n) in ns.iter().enumerate() {
            let wv = rng.bf16(n * k, 0.05);
            // two rows: the tile GEMM runs rows 0..2, the job reads row 0 (row 1 for odd jobs)
            let x = rng.vec(2 * k, 1.0 + i as f32);
            let (wd, xd) = (dev.up(&bf16_bytes(&wv))?, dev.up(&x)?);
            let mut tile = dev.zeros::<f32>(2 * n)?;
            Route::gemm_bf16(dev, &xd, 0, &wd, &mut tile, 2, n, k)?;
            let y = dev.zeros::<f32>(n)?;
            keep.push((wd, xd, tile, y, n, i % 2));
        }
        let mut jobs = Vec::new();
        for (wd, xd, _, y, n, r) in keep.iter_mut() {
            jobs.push((
                dptr(xd, &st) + (*r * k * 4) as u64,
                dptr(wd, &st),
                dptr_mut(y, &st),
                *n,
            ));
        }
        bf16_jobs(dev, &jobs, 1, k, &[], false)?;
        for (_, _, tile, y, n, r) in keep.iter() {
            let t = dev.down(tile, *r * *n, *n)?;
            differ += bits_differ(&dev.down(y, 0, *n)?, &t);
        }
        verdict(
            differ == 0,
            format!(
                "ink2g-gemv-jobs [k={k} jobs={} n={ns:?}] decode vs the tile GEMM bit-differ={differ}",
                ns.len()
            ),
        );
    }

    // ---- expert banks as stored: NVFP4 and MXFP8, expert tiles, the dequant-bf16 red arm
    for (name, fmt) in [
        ("ink2g-gemm-nvfp4", FMT_NVFP4),
        ("ink2g-gemm-mxfp8", FMT_MXFP8),
    ] {
        let (experts, n, k, rows, top_k) = (5usize, 130usize, 96usize, 30usize, 5usize);
        let pairs = rows * top_k;
        let (data, scales, amax, denom, bank_ref) = if fmt == FMT_NVFP4 {
            let codes = rng.bytes(experts * n * k / 2);
            let mut scales = rng.bytes(experts * n * k / 16);
            scales.iter_mut().for_each(|s| *s = 0x20 + (*s % 0x50));
            let amax: Vec<f32> = (0..experts).map(|_| 0.5 + rng.unit()).collect();
            let bank = ops::ExpertBank::Nvfp4 {
                codes: codes.clone(),
                scales: scales.clone(),
                amax: amax.clone(),
                denominator: 2688.0,
                rows: n,
                inputs: k,
            };
            (codes, scales, amax, 2688.0f32, bank)
        } else {
            let mut values = rng.bytes(experts * n * k);
            values.iter_mut().for_each(|v| {
                if *v & 0x7f == 0x7f {
                    *v &= 0x80;
                }
            });
            let mut scales = rng.bytes(experts * n * k / 32);
            scales.iter_mut().for_each(|s| *s = 110 + (*s % 14));
            let bank = ops::ExpertBank::Mxfp8 {
                values: values.clone(),
                exponents: scales.clone(),
                rows: n,
                inputs: k,
            };
            (values, scales, vec![1.0f32], 1.0f32, bank)
        };
        let bank = Bank {
            fmt,
            data: dev.up(&data)?,
            scales: dev.up(&scales)?,
            amax: dev.up(&amax)?,
            denom,
            n,
            k,
        };
        let x = rng.vec(rows * k, 1.0);
        let ids: Vec<u32> = (0..pairs)
            .map(|_| (rng.next() % experts as u64) as u32)
            .collect();
        let words = unsafe { ffi::memra_ink2g_tile_words() } as usize;
        let (table, ntiles) = tiles_table(&ids, words);
        let (xd, td) = (dev.up(&x)?, dev.up(&table)?);
        let mut y = dev.zeros::<f32>(pairs * n)?;
        Route::gemm_bank(dev, &xd, &bank, &td, ntiles, top_k, false, &mut y, false)?;
        let got = dev.down(&y, 0, pairs * n)?;
        Route::gemm_bank(dev, &xd, &bank, &td, ntiles, top_k, false, &mut y, true)?;
        let red = dev.down(&y, 0, pairs * n)?;
        let weights: Vec<Vec<f64>> = (0..experts).map(|e| bank_ref.expert(e)).collect();
        let (mut ratio, mut red_ratio) = (0f64, 0f64);
        for p in 0..pairs {
            let xr = wide(&x[(p / top_k) * k..(p / top_k + 1) * k]);
            let we = &weights[ids[p] as usize];
            for o in 0..n {
                let (mut exact, mut mag, mut rexact) = (0f64, 0f64, 0f64);
                for i in 0..k {
                    let wv = we[o * k + i];
                    exact += wv * xr[i];
                    mag += (wv * xr[i]).abs();
                    rexact +=
                        f64::from(memra_reference::inkling2_actquant::bf16(wv as f32)) * xr[i];
                }
                ratio = ratio.max((f64::from(got[p * n + o]) - exact).abs() / mag.max(1e-300));
                red_ratio =
                    red_ratio.max((f64::from(red[p * n + o]) - rexact).abs() / mag.max(1e-300));
            }
        }
        // a decode step's tiles are built on the device: one pair a tile
        let mut tiles_dev = dev.zeros::<u32>(top_k * words)?;
        let ids_dev = dev.up(&ids[..top_k])?;
        dev.launched("memra_ink2g_tiles", unsafe {
            ffi::memra_ink2g_tiles(
                dptr(&ids_dev, &st) as *const u32,
                dptr_mut(&mut tiles_dev, &st) as *mut u32,
                top_k as i32,
                dev.sp(),
            )
        })?;
        let mut one = dev.zeros::<f32>(top_k * n)?;
        Route::gemm_bank(
            dev, &xd, &bank, &tiles_dev, top_k, top_k, true, &mut one, false,
        )?;
        let mut one_red = dev.zeros::<f32>(top_k * n)?;
        Route::gemm_bank(
            dev,
            &xd,
            &bank,
            &tiles_dev,
            top_k,
            top_k,
            true,
            &mut one_red,
            true,
        )?;
        let alone_red = bits_differ(&dev.down(&one_red, 0, top_k * n)?, &red[..top_k * n]);
        let alone = bits_differ(&dev.down(&one, 0, top_k * n)?, &got[..top_k * n]);
        let bound = (k + 2) as f64 * 2f64.powi(-23);
        let red_moves = bits_differ(&got, &red);
        // MXFP8 weights are exact in bf16: the red arm is the same function there
        let red_ok = if fmt == FMT_NVFP4 {
            red_moves > 0
        } else {
            true
        };
        verdict(
            ratio <= bound && red_ratio <= bound && alone == 0 && alone_red == 0 && red_ok,
            format!(
                "{name} [experts={experts} n={n} k={k} pairs={pairs} tiles={ntiles}] max|err|/sum|p|={ratio:.3e} (bound {bound:.3e}); decode GEMV on device tiles vs the tile GEMM bit-differ={alone} (red arm {alone_red}); red arm dequant-bf16: vs its own reference {red_ratio:.3e}, elements moved {red_moves}/{}",
                pairs * n
            ),
        );
    }

    // ---- embedding and norm
    {
        let (vocab, h, rows) = (50usize, 2304usize, 9usize);
        let table = rng.bf16(vocab * h, 0.02);
        let nw = rng.vec(h, 1.0);
        let ids: Vec<u32> = (0..rows)
            .map(|_| (rng.next() % vocab as u64) as u32)
            .collect();
        let (td, nd, idd) = (dev.up(&bf16_bytes(&table))?, dev.up(&nw)?, dev.up(&ids)?);
        let mut out = dev.zeros::<f32>(rows * h)?;
        dev.launched("memra_ink2g_embed", unsafe {
            ffi::memra_ink2g_embed(
                dptr(&td, &st) as *const c_void,
                dptr(&idd, &st) as *const u32,
                dptr(&nd, &st) as *const f32,
                1e-6,
                dptr_mut(&mut out, &st) as *mut f32,
                rows as i32,
                h as i32,
                dev.sp(),
            )
        })?;
        let got = dev.down(&out, 0, rows * h)?;
        let mut want = Vec::new();
        for id in &ids {
            let row = wide(&table[*id as usize * h..(*id as usize + 1) * h]);
            want.extend(ops::rms_norm(&row, Some(&nw), 1e-6));
        }
        let e1 = worst_rel(&got, &want, 1e-30);
        let x = rng.vec(rows * h, 3.0);
        let xd = dev.up(&x)?;
        dev.launched("memra_ink2g_norm", unsafe {
            ffi::memra_ink2g_norm(
                dptr(&xd, &st) as *const f32,
                dptr(&nd, &st) as *const f32,
                1e-6,
                dptr_mut(&mut out, &st) as *mut f32,
                rows as i32,
                h as i32,
                dev.sp(),
            )
        })?;
        let got = dev.down(&out, 0, rows * h)?;
        let want: Vec<f64> = x
            .chunks_exact(h)
            .flat_map(|row| ops::rms_norm(&wide(row), Some(&nw), 1e-6))
            .collect();
        let e2 = worst_rel(&got, &want, 1e-30);
        verdict(
            e1 <= ROUND && e2 <= ROUND,
            format!(
                "ink2g-embed-norm [rows={rows} hidden={h}] embed max rel={e1:.3e}, norm max rel={e2:.3e} (one f32 rounding {ROUND:.1e})"
            ),
        );
    }

    // ---- depth mix
    {
        let (h, rows, ns, nq) = (2304usize, 7usize, 4usize, 3usize);
        let states: Vec<Vec<f32>> = (0..ns).map(|s| rng.vec(rows * h, 1.0 + s as f32)).collect();
        let queries = rng.vec(nq * h, 2.0);
        let sd: Vec<CudaSlice<f32>> = states.iter().map(|s| dev.up(s)).collect::<Result<_, _>>()?;
        let qd = dev.up(&queries)?;
        let mut out = dev.zeros::<f32>(nq * rows * h)?;
        let ptrs: Vec<u64> = sd.iter().map(|s| dptr(s, &st)).collect();
        let mut scr = dev.zeros::<f64>(rows * nq * ns * 2)?;
        Route::mix(
            dev,
            &ptrs,
            &qd,
            nq,
            1e-6,
            &mut out,
            rows * h,
            rows,
            h,
            &mut scr,
        )?;
        let got = dev.down(&out, 0, nq * rows * h)?;
        // the #1397 form (one block per row) on the same inputs: the split form's bits must equal it
        let raw: Vec<*const f32> = ptrs.iter().map(|p| *p as *const f32).collect();
        dev.launched("memra_ink2g_mix_v0", unsafe {
            ffi::memra_ink2g_mix_v0(
                raw.as_ptr(),
                ns as i32,
                dptr(&qd, &st) as *const f32,
                nq as i32,
                1e-6,
                dptr_mut(&mut out, &st) as *mut f32,
                (rows * h) as i64,
                rows as i32,
                h as i32,
                dev.sp(),
            )
        })?;
        let v0_differ = bits_differ(&dev.down(&out, 0, nq * rows * h)?, &got);
        let mut worst = 0f64;
        for r in 0..rows {
            let wides: Vec<Vec<f64>> = states
                .iter()
                .map(|s| wide(&s[r * h..(r + 1) * h]))
                .collect();
            let refs: Vec<&[f64]> = wides.iter().map(Vec::as_slice).collect();
            for (q, want) in ops::depth_mix(&queries, &refs, 1e-6).iter().enumerate() {
                let at = (q * rows + r) * h;
                worst = worst.max(worst_rel(&got[at..at + h], want, 1e-9));
            }
        }
        verdict(
            worst <= 4.0 * ROUND && v0_differ == 0,
            format!(
                "ink2g-mix [rows={rows} states={ns} queries={nq}] max rel={worst:.3e}; split form vs the #1397 form bit-differ={v0_differ}"
            ),
        );
    }

    // ---- loop controller
    {
        let (h, rows, rank) = (2304usize, 5usize, 64usize);
        let (x, msg) = (rng.vec(rows * h, 2.0), rng.vec(rows * h, 0.7));
        let (down, forget, gain) = (
            rng.bf16(rank * 2 * h, 0.02),
            rng.bf16(h * rank, 0.1),
            rng.bf16(h * rank, 0.1),
        );
        let (xd, md) = (dev.up(&x)?, dev.up(&msg)?);
        let (dd, fd, gd) = (
            dev.up(&bf16_bytes(&down))?,
            dev.up(&bf16_bytes(&forget))?,
            dev.up(&bf16_bytes(&gain))?,
        );
        let mut out = dev.zeros::<f32>(rows * h)?;
        let mut scr = dev.zeros::<f64>(rows * rank)?;
        dev.launched("memra_ink2g_controller", unsafe {
            ffi::memra_ink2g_controller(
                dptr(&xd, &st) as *const f32,
                dptr(&md, &st) as *const f32,
                dptr(&dd, &st) as *const c_void,
                dptr(&fd, &st) as *const c_void,
                dptr(&gd, &st) as *const c_void,
                1e-6,
                dptr_mut(&mut out, &st) as *mut f32,
                rows as i32,
                h as i32,
                rank as i32,
                dptr_mut(&mut scr, &st) as *mut f64,
                (rows * rank) as i64,
                dev.sp(),
            )
        })?;
        let got = dev.down(&out, 0, rows * h)?;
        // the #1397 form (one block per row), and in place (out = x) as the route runs it
        let mut v0 = dev.zeros::<f32>(rows * h)?;
        dev.launched("memra_ink2g_controller_v0", unsafe {
            ffi::memra_ink2g_controller_v0(
                dptr(&xd, &st) as *const f32,
                dptr(&md, &st) as *const f32,
                dptr(&dd, &st) as *const c_void,
                dptr(&fd, &st) as *const c_void,
                dptr(&gd, &st) as *const c_void,
                1e-6,
                dptr_mut(&mut v0, &st) as *mut f32,
                rows as i32,
                h as i32,
                rank as i32,
                dev.sp(),
            )
        })?;
        let mut inplace = dev.up(&x)?;
        let ip = dptr_mut(&mut inplace, &st);
        dev.launched("memra_ink2g_controller", unsafe {
            ffi::memra_ink2g_controller(
                ip as *const f32,
                dptr(&md, &st) as *const f32,
                dptr(&dd, &st) as *const c_void,
                dptr(&fd, &st) as *const c_void,
                dptr(&gd, &st) as *const c_void,
                1e-6,
                ip as *mut f32,
                rows as i32,
                h as i32,
                rank as i32,
                dptr_mut(&mut scr, &st) as *mut f64,
                (rows * rank) as i64,
                dev.sp(),
            )
        })?;
        let v0_differ = bits_differ(&dev.down(&v0, 0, rows * h)?, &got)
            + bits_differ(&dev.down(&inplace, 0, rows * h)?, &got);
        let want: Vec<f64> = (0..rows)
            .flat_map(|r| {
                ops::controller(
                    &wide(&x[r * h..(r + 1) * h]),
                    &wide(&msg[r * h..(r + 1) * h]),
                    &down,
                    &forget,
                    &gain,
                    1e-6,
                )
            })
            .collect();
        let worst = worst_rel(&got, &want, 1e-6);
        verdict(
            worst <= 4.0 * ROUND && v0_differ == 0,
            format!(
                "ink2g-controller [rows={rows} rank={rank}] max rel={worst:.3e}; split form (and in place) vs the #1397 form bit-differ={v0_differ}"
            ),
        );
    }

    // ---- clip / tau / value norm, and the ring destination
    {
        let (rows, heads, width, cap, pos0, floor) =
            (6usize, 24usize, 128usize, 8usize, 21u64, 24u32);
        let x = rng.vec(rows * heads * width, 3.0);
        let scale = rng.vec(heads * width, 1.0);
        let (xd, sd) = (dev.up(&x)?, dev.up(&scale)?);
        let mut out = dev.zeros::<f32>(rows * heads * width)?;
        let mut ring = dev.zeros::<f32>(cap * heads * width)?;
        let launch = |mode: i32,
                      scaled: bool,
                      thr: f64,
                      log_floor: i32,
                      dst: u64,
                      cap: usize|
         -> Result<(), String> {
            dev.launched("memra_ink2g_heads", unsafe {
                ffi::memra_ink2g_heads(
                    mode,
                    dptr(&xd, &st) as *const f32,
                    if scaled {
                        dptr(&sd, &st) as *const f32
                    } else {
                        std::ptr::null()
                    },
                    thr,
                    1e-6,
                    std::ptr::null(),
                    pos0 as i64,
                    log_floor,
                    0.1,
                    dst as *mut f32,
                    cap as i64,
                    rows as i32,
                    heads as i32,
                    width as i32,
                    dev.sp(),
                )
            })
        };
        let outp = dptr_mut(&mut out, &st);
        launch(0, true, 22.627, floor as i32, outp, 0)?;
        let got = dev.down(&out, 0, rows * heads * width)?;
        let mut want = Vec::new();
        for r in 0..rows {
            let mut row = wide(&x[r * heads * width..(r + 1) * heads * width]);
            let tau = ops::log_position_scale(pos0 + r as u64, floor, 0.1);
            ops::clip_heads(&mut row, width, 22.627, 1e-6, Some(&scale), tau);
            want.extend(row);
        }
        let e_clip = worst_rel(&got, &want, 1e-30);
        // value norm into a ring of 8 rows: row r lands at (pos0 + r) % cap
        let ringp = dptr_mut(&mut ring, &st);
        launch(1, false, 0.0, 0, ringp, cap)?;
        let got = dev.down(&ring, 0, cap * heads * width)?;
        let mut e_norm = 0f64;
        for r in 0..rows {
            let at = ((pos0 as usize + r) % cap) * heads * width;
            let want: Vec<f64> = x[r * heads * width..(r + 1) * heads * width]
                .chunks_exact(width)
                .flat_map(|head| ops::rms_norm(&wide(head), None, 1e-6))
                .collect();
            e_norm = e_norm.max(worst_rel(&got[at..at + heads * width], &want, 1e-30));
        }
        verdict(
            e_clip <= 2.0 * ROUND && e_norm <= ROUND,
            format!(
                "ink2g-heads [rows={rows} heads={heads} width={width}] clip+scale+tau max rel={e_clip:.3e}, value norm into a ring max rel={e_norm:.3e}"
            ),
        );
    }

    // ---- short convolutions: carried state equals one call, the red arm does not
    for (name, dynamic) in [("ink2g-conv-static", false), ("ink2g-conv-dynamic", true)] {
        let (total, c, k, groups) = (11usize, 1024usize, 4usize, 8usize);
        let x = rng.vec(total * c, 1.0);
        let add = rng.vec(total * c, 1.0);
        let taps = rng.bf16(c * k, 0.3);
        let dyn_taps = rng.vec(total * groups * k, 0.3);
        let mut history = ops::ConvHistory::default();
        let mut want = Vec::new();
        for r in 0..total {
            let row = wide(&x[r * c..(r + 1) * c]);
            let out = if dynamic {
                ops::short_conv_dynamic(
                    &row,
                    &mut history,
                    &taps,
                    &wide(&dyn_taps[r * groups * k..(r + 1) * groups * k]),
                    k,
                    groups,
                )
            } else {
                ops::short_conv_static(&row, &mut history, &taps, k)
            };
            want.extend(
                out.iter()
                    .zip(&add[r * c..(r + 1) * c])
                    .map(|(o, a)| f64::from(*a) + o),
            );
        }
        let (xd, ad, td, dd) = (
            dev.up(&x)?,
            dev.up(&add)?,
            dev.up(&taps)?,
            dev.up(&dyn_taps)?,
        );
        let run = |splits: &[usize], carry: bool| -> Result<Vec<f32>, String> {
            // the committed history and the one a call writes, swapped after every call
            let mut states = [
                dev.zeros::<f32>((k - 1) * c)?,
                dev.zeros::<f32>((k - 1) * c)?,
            ];
            let mut cur = 0usize;
            let mut out = dev.zeros::<f32>(total * c)?;
            let mut at = 0usize;
            for rows in splits {
                dev.launched("memra_ink2g_conv", unsafe {
                    ffi::memra_ink2g_conv(
                        i32::from(dynamic),
                        (dptr(&xd, &st) + (at * c * 4) as u64) as *const f32,
                        dptr(&states[cur], &st) as *const f32,
                        if carry {
                            dptr_mut(&mut states[1 - cur], &st) as *mut f32
                        } else {
                            std::ptr::null_mut()
                        },
                        dptr(&td, &st) as *const f32,
                        (dptr(&dd, &st) + (at * groups * k * 4) as u64) as *const f32,
                        groups as i32,
                        (dptr(&ad, &st) + (at * c * 4) as u64) as *const f32,
                        (dptr_mut(&mut out, &st) + (at * c * 4) as u64) as *mut f32,
                        *rows as i32,
                        c as i32,
                        k as i32,
                        dev.sp(),
                    )
                })?;
                cur = 1 - cur;
                at += rows;
            }
            dev.down(&out, 0, total * c)
        };
        let whole = run(&[total], true)?;
        let split = run(&[5, 1, 1, 3, 1], true)?;
        let dropped = run(&[5, 1, 1, 3, 1], false)?;
        let e = worst_rel(&whole, &want, 1e-6);
        let carried = bits_differ(&whole, &split);
        let red = bits_differ(&whole, &dropped);
        verdict(
            e <= 4.0 * ROUND && carried == 0 && red > 0,
            format!(
                "{name} [rows={total} channels={c} kernel={k}] max rel={e:.3e}; calls of 5,1,1,3,1 vs one call bit-differ={carried}; red arm conv-state moved {red}/{}",
                total * c
            ),
        );
    }

    // ---- relative-bias attention with the per-query sink
    // The long cell crosses several INK2G_ATTN_TILE key tiles.
    for (name, window, extent, mask, cap, total, heads, kvh) in [
        (
            "ink2g-attn-sliding",
            8usize,
            8usize,
            true,
            16usize,
            40usize,
            24usize,
            8usize,
        ),
        ("ink2g-attn-full", 0, 12, false, 64, 40, 24, 8),
        ("ink2g-attn-full-masked", 0, 12, true, 64, 40, 24, 8),
        ("ink2g-attn-full-long", 0, 12, false, 2600, 2600, 2, 1),
    ] {
        let (dim, rank) = (128usize, 16usize);
        let kvw = kvh * dim;
        let q = rng.vec(total * heads * dim, 1.5);
        let rel = rng.vec(total * heads * rank, 1.0);
        let table = rng.bf16(rank * extent, 0.5);
        let sink = rng.vec(total * heads, 2.0);
        let keys = rng.vec(total * kvw, 1.5);
        let values = rng.vec(total * kvw, 1.0);
        let shape = ops::AttentionShape {
            query_heads: heads,
            kv_heads: kvh,
            head_dim: dim,
            window: (window > 0).then_some(window),
            extent,
            mask_beyond_extent: mask,
        };
        let positions: Vec<u64> = (0..total as u64).collect();
        let mut want = Vec::new();
        for r in 0..total {
            let bias = ops::relative_bias(
                &wide(&rel[r * heads * rank..(r + 1) * heads * rank]),
                &table,
                rank,
                extent,
            );
            want.extend(ops::attend(
                &shape,
                &wide(&q[r * heads * dim..(r + 1) * heads * dim]),
                &bias,
                &wide(&sink[r * heads..(r + 1) * heads]),
                r as u64,
                ops::CachedRows {
                    positions: &positions[..=r],
                    keys: &wide(&keys[..(r + 1) * kvw]),
                    values: &wide(&values[..(r + 1) * kvw]),
                },
            ));
        }
        let (qd, rd, td, sd) = (dev.up(&q)?, dev.up(&rel)?, dev.up(&table)?, dev.up(&sink)?);
        let run = |splits: &[usize]| -> Result<Vec<f32>, String> {
            let mut kc = dev.zeros::<f32>(cap * kvw)?;
            let mut vc = dev.zeros::<f32>(cap * kvw)?;
            let mut out = dev.zeros::<f32>(total * heads * dim)?;
            let attention_words = attention_workspace_words(
                heads,
                cap,
                heads * dim,
                dev.exl3_options.attention_value_chunk,
                1,
            )?;
            let mut ascr = dev.zeros::<f64>(attention_words)?;
            let mut at = 0usize;
            for rows in splits {
                // the rows of the call enter the cache before any row attends
                for r in at..at + rows {
                    let slot = r % cap;
                    let mut kv = kc
                        .try_slice_mut(slot * kvw..(slot + 1) * kvw)
                        .ok_or("ring row")?;
                    dev.st
                        .memcpy_htod(&keys[r * kvw..(r + 1) * kvw], &mut kv)
                        .map_err(|e| format!("{e:?}"))?;
                    let mut vv = vc
                        .try_slice_mut(slot * kvw..(slot + 1) * kvw)
                        .ok_or("ring row")?;
                    dev.st
                        .memcpy_htod(&values[r * kvw..(r + 1) * kvw], &mut vv)
                        .map_err(|e| format!("{e:?}"))?;
                }
                dev.launched("memra_ink2g_attn", unsafe {
                    ffi::memra_ink2g_attn_planned(
                        (dptr(&qd, &st) + (at * heads * dim * 4) as u64) as *const f32,
                        (dptr(&rd, &st) + (at * heads * rank * 4) as u64) as *const f32,
                        dptr(&td, &st) as *const f32,
                        (dptr(&sd, &st) + (at * heads * 4) as u64) as *const f32,
                        dptr(&kc, &st) as *const f32,
                        dptr(&vc, &st) as *const f32,
                        cap as i64,
                        std::ptr::null(),
                        at as i64,
                        window as i32,
                        extent as i32,
                        i32::from(mask),
                        (dptr_mut(&mut out, &st) + (at * heads * dim * 4) as u64) as *mut f32,
                        *rows as i32,
                        heads as i32,
                        kvh as i32,
                        dim as i32,
                        rank as i32,
                        // a call of one row runs the split form
                        dptr_mut(&mut ascr, &st) as *mut f64,
                        cap as i64,
                        i32::from(dev.exl3_options.attention_tile_cache),
                        dev.exl3_options.attention_value_chunk as i32,
                        attention_words,
                        0,
                        dev.sp(),
                    )
                })?;
                dev.sync()?;
                at += rows;
            }
            dev.down(&out, 0, total * heads * dim)
        };
        let chunked = run(&vec![8; total / 8])?;
        let ones = run(&vec![1; total])?;
        // against the scale of a value row: an output is a convex mix of values of order 1
        let e = worst_rel(&chunked, &want, 1.0);
        let alone = bits_differ(&chunked, &ones);
        verdict(
            e <= ROUND && alone == 0,
            format!(
                "{name} [positions={total} window={window} extent={extent} mask_beyond={mask} cache rows={cap}] max |err| / (|ref| + 1)={e:.3e}; calls of 8 vs calls of 1 bit-differ={alone}"
            ),
        );
    }

    // ---- router: rank order, ties to the lower expert, the ties-high red arm
    {
        let (rows, experts, top_k) = (9usize, 128usize, 8usize);
        let mut logits = rng.vec(rows * experts, 2.0);
        // rows 0..3 hold exact ties across the selection edge
        for r in 0..3 {
            for i in 0..experts {
                logits[r * experts + i] = [0.5f32, -0.25, 0.5, 1.0][(i + r) % 4];
            }
        }
        // a zero selection bias: the constructed ties stay ties
        let bias = vec![0f32; experts];
        let (ld, bd) = (dev.up(&logits)?, dev.up(&bias)?);
        let mut ids = dev.zeros::<u32>(rows * top_k)?;
        let mut wts = dev.zeros::<f32>(rows * top_k)?;
        let mut margin = dev.zeros::<f32>(rows)?;
        let mut run = |tie_high: i32| -> Result<(Vec<u32>, Vec<f32>), String> {
            dev.launched("memra_ink2g_route", unsafe {
                ffi::memra_ink2g_route_ex(
                    dptr(&ld, &st) as *const f32,
                    dptr(&bd, &st) as *const f32,
                    8.0,
                    top_k as i32,
                    tie_high,
                    dptr_mut(&mut ids, &st) as *mut u32,
                    dptr_mut(&mut wts, &st) as *mut f32,
                    dptr_mut(&mut margin, &st) as *mut f32,
                    rows as i32,
                    experts as i32,
                    i32::from(dev.exl3_options.router_shortlist),
                    dev.sp(),
                )
            })?;
            Ok((
                dev.down(&ids, 0, rows * top_k)?,
                dev.down(&wts, 0, rows * top_k)?,
            ))
        };
        let (got_ids, got_wts) = run(0)?;
        let (red_ids, _) = run(1)?;
        let (mut id_bad, mut w_err) = (0usize, 0f64);
        for r in 0..rows {
            let (sel, weights) = ops::route(
                &wide(&logits[r * experts..(r + 1) * experts]),
                &{
                    // the router's weight is the identity here: logits are given directly
                    let mut eye = vec![0f32; experts * experts];
                    for i in 0..experts {
                        eye[i * experts + i] = 1.0;
                    }
                    eye
                },
                Some(&bias),
                top_k,
                8.0,
            );
            for j in 0..top_k {
                if got_ids[r * top_k + j] as usize != sel[j] {
                    id_bad += 1;
                }
            }
            w_err = w_err.max(worst_rel(
                &got_wts[r * top_k..(r + 1) * top_k],
                &weights,
                1e-30,
            ));
        }
        let red_rows = (0..rows)
            .filter(|r| got_ids[r * top_k..(r + 1) * top_k] != red_ids[r * top_k..(r + 1) * top_k])
            .count();
        let untied_same = (3..rows)
            .all(|r| got_ids[r * top_k..(r + 1) * top_k] == red_ids[r * top_k..(r + 1) * top_k]);
        verdict(
            id_bad == 0 && w_err <= ROUND && red_rows == 3 && untied_same,
            format!(
                "ink2g-route [rows={rows} experts={experts} top_k={top_k}] picks in rank order differ={id_bad}, weights max rel={w_err:.3e}; red arm ties-high moved {red_rows}/3 tied rows and no untied row"
            ),
        );
    }

    // ---- softcapped SwiGLU, the routed sum, softcap and argmax
    {
        let (pairs, f, h, top_k) = (16usize, 1152usize, 2304usize, 8usize);
        let gu = rng.vec(pairs * 2 * f, 6.0);
        let wts = rng.vec(pairs, 1.0);
        let (gd, wd) = (dev.up(&gu)?, dev.up(&wts)?);
        let mut act = dev.zeros::<f32>(pairs * f)?;
        dev.launched("memra_ink2g_swiglu", unsafe {
            ffi::memra_ink2g_swiglu(
                dptr(&gd, &st) as *const f32,
                dptr(&wd, &st) as *const f32,
                4.0,
                25.0,
                dptr_mut(&mut act, &st) as *mut f32,
                pairs as i32,
                f as i32,
                dev.sp(),
            )
        })?;
        let got = dev.down(&act, 0, pairs * f)?;
        let want: Vec<f64> = (0..pairs * f)
            .map(|i| {
                ops::softcapped_swiglu(f64::from(gu[2 * i]), f64::from(gu[2 * i + 1]), 4.0, 25.0)
                    * f64::from(wts[i / f])
            })
            .collect();
        let e_act = worst_rel(&got, &want, 1e-30);
        let dn = rng.vec(pairs * h, 1.0);
        let dd = dev.up(&dn)?;
        let rows = pairs / top_k;
        let mut out = dev.zeros::<f32>(rows * h)?;
        dev.launched("memra_ink2g_sum", unsafe {
            ffi::memra_ink2g_sum(
                dptr(&dd, &st) as *const f32,
                std::ptr::null(),
                dptr_mut(&mut out, &st) as *mut f32,
                rows as i32,
                top_k as i32,
                h as i32,
                dev.sp(),
            )
        })?;
        let got = dev.down(&out, 0, rows * h)?;
        let want: Vec<f64> = (0..rows * h)
            .map(|i| {
                (0..top_k)
                    .map(|s| f64::from(dn[((i / h) * top_k + s) * h + i % h]))
                    .sum()
            })
            .collect();
        let e_sum = worst_rel(&got, &want, 1e-6);
        // softcap, then the first of equal maxima
        let n = 5000usize;
        let mut logits = rng.vec(2 * n, 20.0);
        logits[777] = 500.0;
        logits[4000] = 500.0;
        logits[n + 3] = 400.0;
        let mut ld = dev.up(&logits)?;
        let mut best = dev.zeros::<u32>(2)?;
        dev.launched("memra_ink2g_head", unsafe {
            ffi::memra_ink2g_head(
                dptr_mut(&mut ld, &st) as *mut f32,
                30.0,
                dptr_mut(&mut best, &st) as *mut u32,
                2,
                n as i32,
                dev.sp(),
            )
        })?;
        let capped = dev.down(&ld, 0, 2 * n)?;
        let want: Vec<f64> = logits
            .iter()
            .map(|v| ops::softcap(f64::from(*v), 30.0))
            .collect();
        let e_cap = worst_rel(&capped, &want, 1e-30);
        let best = dev.down(&best, 0, 2)?;
        verdict(
            e_act <= 2.0 * ROUND && e_sum <= 2.0 * ROUND && e_cap <= ROUND && best == [777, 3],
            format!(
                "ink2g-swiglu-sum-head SwiGLU max rel={e_act:.3e}, routed sum max rel={e_sum:.3e}, softcap max rel={e_cap:.3e}, argmax {best:?} (first of equal maxima: [777, 3])"
            ),
        );
    }

    let mut skipped: Vec<String> = Vec::new();
    // ---- the declared expert program end to end (declared_experts) against the reference block
    // (memra_reference::inkling2_actquant::expert_block_*), as one call of several rows (host
    // groups) and as one call per row (device groups): the two must be bit-identical, since each
    // routed pair owns its quantized row.
    if unsafe { ffi::memra_ink2_actq_built() } == 1 {
        use memra_reference::inkling2_actquant as aq;
        for (name, fmt) in [
            ("ink2g-moe-declared-nvfp4", FMT_NVFP4),
            ("ink2g-moe-declared-mxfp8", FMT_MXFP8),
        ] {
            let (experts, hidden, width, rows, top_k) =
                (6usize, 256usize, 128usize, 9usize, 4usize);
            let pairs = rows * top_k;
            let caps = (4.0f32, 25.0f32);
            // (data, scales, amax) of a bank [experts, n, k] in the stored layout
            let mut make = |n: usize, k: usize| -> (Vec<u8>, Vec<u8>, Vec<f32>) {
                if fmt == FMT_NVFP4 {
                    let codes = rng.bytes(experts * n * k / 2);
                    let mut scales = rng.bytes(experts * n * k / 16);
                    scales.iter_mut().for_each(|s| *s = 0x20 + (*s % 0x50));
                    let amax = (0..experts).map(|_| 0.5 + rng.unit()).collect();
                    (codes, scales, amax)
                } else {
                    let mut values = rng.bytes(experts * n * k);
                    values.iter_mut().for_each(|v| {
                        if *v & 0x7f == 0x7f {
                            *v &= 0x80;
                        }
                    });
                    let mut scales = rng.bytes(experts * n * k / 32);
                    scales.iter_mut().for_each(|s| *s = 116 + (*s % 6));
                    (values, scales, vec![1.0f32])
                }
            };
            let (d13, s13, a13) = make(2 * width, hidden);
            let (d2, s2, a2) = make(hidden, width);
            let denom = if fmt == FMT_NVFP4 { 2688.0f32 } else { 1.0 };
            let bank = |data: &[u8], scales: &[u8], amax: &[f32], n: usize, k: usize| {
                Ok::<Bank, String>(Bank {
                    fmt,
                    data: dev.up(data)?,
                    scales: dev.up(scales)?,
                    amax: dev.up(amax)?,
                    denom,
                    n,
                    k,
                })
            };
            let w13 = bank(&d13, &s13, &a13, 2 * width, hidden)?;
            let w2 = bank(&d2, &s2, &a2, hidden, width)?;
            let x: Vec<f32> = rng.vec(rows * hidden, 1.0);
            // top_k distinct experts per row, in rank order
            let mut ids = Vec::with_capacity(pairs);
            for _ in 0..rows {
                let mut picked: Vec<u32> = Vec::new();
                while picked.len() < top_k {
                    let e = (rng.next() % experts as u64) as u32;
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                ids.extend(picked);
            }
            let wts: Vec<f32> = (0..pairs).map(|_| 0.25 + rng.unit()).collect();
            let mut dq =
                DeclaredWork::alloc(dev, pairs, hidden, width)?.with_red(dev, pairs, top_k)?;
            let (xd, idd, wd) = (dev.up(&x)?, dev.up(&ids)?, dev.up(&wts)?);
            let mut out = dev.zeros::<f32>(rows * hidden)?;
            declared_experts(
                dev,
                &mut dq,
                &xd,
                &idd,
                &wd,
                Some(&ids),
                &w13,
                &w2,
                (rows, top_k, hidden, width),
                caps,
                DeclaredRed::default(),
                &mut out,
            )?;
            let got = dev.down(&out, 0, rows * hidden)?;
            // the red arms, each from fresh buffers
            let mut red_moved = Vec::new();
            for red in [
                DeclaredRed {
                    weight_after_down: true,
                    ..DeclaredRed::default()
                },
                DeclaredRed {
                    token_rows: true,
                    ..DeclaredRed::default()
                },
            ] {
                let mut rq =
                    DeclaredWork::alloc(dev, pairs, hidden, width)?.with_red(dev, pairs, top_k)?;
                let mut ro = dev.zeros::<f32>(rows * hidden)?;
                declared_experts(
                    dev,
                    &mut rq,
                    &xd,
                    &idd,
                    &wd,
                    Some(&ids),
                    &w13,
                    &w2,
                    (rows, top_k, hidden, width),
                    caps,
                    red,
                    &mut ro,
                )?;
                red_moved.push(bits_differ(&dev.down(&ro, 0, rows * hidden)?, &got));
            }
            let mut alone = 0usize;
            for r in 0..rows {
                let (xr, ir, wr) = (
                    dev.up(&x[r * hidden..(r + 1) * hidden])?,
                    dev.up(&ids[r * top_k..(r + 1) * top_k])?,
                    dev.up(&wts[r * top_k..(r + 1) * top_k])?,
                );
                let mut one = dev.zeros::<f32>(hidden)?;
                declared_experts(
                    dev,
                    &mut dq,
                    &xr,
                    &ir,
                    &wr,
                    None,
                    &w13,
                    &w2,
                    (1, top_k, hidden, width),
                    caps,
                    DeclaredRed::default(),
                    &mut one,
                )?;
                alone += bits_differ(
                    &dev.down(&one, 0, hidden)?,
                    &got[r * hidden..(r + 1) * hidden],
                );
            }
            let situ = aq::situ_tables(caps.0, caps.1);
            let (mut worst, mut equal) = (0f64, 0usize);
            for r in 0..rows {
                let row: Vec<f32> = x[r * hidden..(r + 1) * hidden]
                    .iter()
                    .map(|v| aq::bf16(*v))
                    .collect();
                let sel: Vec<usize> = ids[r * top_k..(r + 1) * top_k]
                    .iter()
                    .map(|e| *e as usize)
                    .collect();
                let gamma = &wts[r * top_k..(r + 1) * top_k];
                let want = if fmt == FMT_NVFP4 {
                    let up = aq::Nvfp4Experts {
                        codes: &d13,
                        scales: &s13,
                        amax: &a13,
                        denominator: denom,
                        n: 2 * width,
                        k: hidden,
                    };
                    let down = aq::Nvfp4Experts {
                        codes: &d2,
                        scales: &s2,
                        amax: &a2,
                        denominator: denom,
                        n: hidden,
                        k: width,
                    };
                    aq::expert_block_w4a4(
                        &row,
                        &sel,
                        gamma,
                        &up,
                        &down,
                        &situ,
                        aq::Accumulation::Sm120,
                    )
                    .out
                } else {
                    let up = aq::Mxfp8Experts {
                        values: &d13,
                        exponents: &s13,
                        n: 2 * width,
                        k: hidden,
                    };
                    let down = aq::Mxfp8Experts {
                        values: &d2,
                        exponents: &s2,
                        n: hidden,
                        k: width,
                    };
                    aq::expert_block_w8a8(
                        &row,
                        &sel,
                        gamma,
                        &up,
                        &down,
                        &situ,
                        aq::Accumulation::Sm120,
                    )
                    .out
                };
                let g = &got[r * hidden..(r + 1) * hidden];
                let (mut num, mut den) = (0f64, 0f64);
                for (a, b) in g.iter().zip(&want) {
                    num += (f64::from(*a) - f64::from(*b)).powi(2);
                    den += f64::from(*b).powi(2);
                    equal += usize::from(a.to_bits() == b.to_bits());
                }
                worst = worst.max((num / den.max(1e-300)).sqrt());
            }
            // Bit for bit: every bf16 output equals the reference block's. Each red arm must
            // move outputs.
            let total = rows * hidden;
            verdict(
                equal == total && alone == 0 && red_moved.iter().all(|m| *m > 0),
                format!(
                    "{name} [rows={rows} top_k={top_k} hidden={hidden} width={width}] vs the reference block: bf16 outputs equal {equal}/{total} (worst row rel L2 {worst:.3e}); one call per row vs one call bit-differ={alone}; red arms moved: weight-after-down {}/{total}, token-rows {}/{total}",
                    red_moved[0], red_moved[1]
                ),
            );
        }
    } else {
        skipped.push(
            "ink2g-moe-declared-nvfp4 / -mxfp8 SKIP: this build has no block-scaled act-quant target"
                .to_string(),
        );
    }
    // ---- load-time refusals of the expert scale planes
    {
        let refused = [
            check_ue8m0("mxfp8", &[127, 0xFF, 120]).is_err(),
            check_nvfp4_globals("nvfp4", &[1.0, f32::NAN], 2688.0).is_err(),
            check_nvfp4_globals("nvfp4", &[1.0, f32::INFINITY], 2688.0).is_err(),
            check_nvfp4_globals("nvfp4", &[1.0, 0.0], 2688.0).is_err(),
            check_nvfp4_globals("nvfp4", &[1.0, -2.0], 2688.0).is_err(),
            check_nvfp4_globals("nvfp4", &[1.0, 2.0], 0.0).is_err(),
        ];
        let accepted = check_ue8m0("mxfp8", &[0, 127, 254]).is_ok()
            && check_nvfp4_globals("nvfp4", &[0.5, 3.0], 2688.0).is_ok();
        verdict(
            refused.iter().all(|r| *r) && accepted,
            format!(
                "ink2g-load-refusals E8M0 0xFF, NVFP4 amax NaN / inf / 0 / negative, denominator 0: refused {}/{}; valid planes accepted {accepted}",
                refused.iter().filter(|r| **r).count(),
                refused.len()
            ),
        );
    }
    dev.sync()?;
    lines.extend(skipped);
    Ok((lines, fails))
}

#[cfg(test)]
#[test]
fn norm_destinations_preserve_all_pending_sources_and_projection_inputs() {
    let (normalized, mixed, residual, controller, stride) = (0, 128, 640, 896, 128);
    for src in [
        [residual; 3],
        [mixed; 3],
        [mixed, mixed + stride, mixed + 2 * stride],
        [controller, controller + stride, controller + 2 * stride],
    ] {
        let dest = qkv_norm_targets(normalized, mixed, stride, src);
        for split_norm in [false, true] {
            let mut result = dest;
            for i in 0..3 {
                if let Some(j) = (0..i).find(|&j| src[j] == src[i] && !split_norm) {
                    result[i] = result[j];
                } else {
                    assert!(!src[i..].contains(&result[i]));
                    assert!(!result[..i].contains(&result[i]));
                }
            }
            assert!(
                result.iter().all(|&v| v == normalized
                    || [mixed, mixed + stride, mixed + 2 * stride].contains(&v))
            );
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod attention_workspace_tests {
    use super::{attention_workspace_words, maximum_attention_context};

    #[test]
    fn capacity_counts_preallocated_workspace_once_at_segment_boundaries() {
        let (heads, width, kv, window) = (3, 15, 192, 65);
        assert_eq!(
            attention_workspace_words(heads, 65, width, 0, 1).unwrap(),
            195
        );
        assert_eq!(
            attention_workspace_words(heads, 65, width, 64, 1).unwrap(),
            258
        );
        assert_eq!(attention_workspace_words(3, 66, width, 64, 1).unwrap(), 262);
        assert!(attention_workspace_words(usize::MAX, 2, 2, 64, 1).is_err());
        assert_eq!(
            attention_workspace_words(48, 8704, 6144, 64, 16).unwrap(),
            48 * 8704 * 16
        );
        for (chunk, partial_mib) in [(512, 48), (1024, 24)] {
            let scores = 48 * 262144;
            assert_eq!(
                attention_workspace_words(48, 262144, 6144, chunk, 1).unwrap() * 8,
                (scores + 48) * 8 + partial_mib * 1024 * 1024
            );
        }
        assert!(attention_workspace_words(2, usize::MAX / 2, 128, 0, 16).is_err());
        for (chunk, score_rows) in [
            (0, 1),
            (64, 1),
            (128, 1),
            (512, 1),
            (1024, 1),
            (0, 2),
            (0, 4),
            (512, 2),
            (1024, 4),
            (0, 16),
            (64, 16),
            (128, 16),
            (512, 16),
            (1024, 16),
        ] {
            for context in [1, 17, 64, 65, 127, 128, 129, 513, 1025, 8704, 33280, 262144] {
                let workspace =
                    attention_workspace_words(heads, window.max(context), width, chunk, score_rows)
                        .unwrap()
                        * 8;
                for credit in [0, 4096, workspace, workspace + 128] {
                    let total = context * kv + workspace.saturating_sub(credit);
                    assert_eq!(
                        maximum_attention_context(
                            total, kv, window, heads, width, chunk, score_rows, credit
                        ),
                        context
                    );
                    assert_eq!(
                        maximum_attention_context(
                            total - 1,
                            kv,
                            window,
                            heads,
                            width,
                            chunk,
                            score_rows,
                            credit
                        ),
                        context - 1
                    );
                }
            }
        }
    }
}
