//! DFlash block-diffusion drafter (DFLASH-BRINGUP-PLAN.md, 2026-07-13).
//!
//! 5-layer qwen3-class mini-transformer that drafts a 16-token block in ONE non-causal
//! forward, conditioned on the TARGET's hidden states at 6 tapped layers (concatenated
//! through `fc` + `hidden_norm`). No embed / lm_head of its own — the round reuses the
//! target's. Reference: z-lab/dflash `dflash/model.py` (semantics frozen in the plan doc);
//! oracle: tools/dflash_oracle.py -> /data/cache/dflash-oracle.npz.
//!
//! FIRST LIGHT = f32-resident weights + fresh full-context forward (no draft KV cache) —
//! correctness vs the oracle, then the cache/quant/window arms land measurement-gated.

use crate::Engine;
use crate::model::GpuTensor;
use cudarc::driver::CudaSlice;
use sha2::{Digest, Sha256};

/// `Debug` (lane/spill-c-20260919 day 56): the host tier's contracts door names a DFlash tail's
/// program with this config's `Debug` form (`host_tier_tail_program` in memra-server).
#[derive(Debug)]
pub struct DflashCfg {
    pub hidden: usize,                // 5376
    pub n_head: usize,                // 64
    pub n_kv: usize,                  // 8
    pub head_dim: usize,              // 128
    pub n_ff: usize,                  // 10752
    pub n_layer: usize,               // 5
    pub eps: f32,                     // 1e-6
    pub rope_theta: f32,              // 1e6
    pub block_size: usize,            // 16
    pub mask_token_id: u32,           // 4
    pub target_layer_ids: Vec<usize>, // [1,12,23,35,46,57]
    pub sliding_window: usize,        // 2048
    /// true = sliding_attention for that layer (4x true + 1x false on the 31B draft).
    pub layer_sliding: Vec<bool>,
    /// Checkpoint training-strategy census (`dspark_strategy_census` over the raw
    /// config.json): true = a SpecForge DSPARK-strategy export (shifted labels, ALL rows
    /// supervised — the q38 arm-a family). Keys the HARVEST DEFAULT strategy-keyed,
    /// never env-keyed (owner-ratified 2026-08-20 after B1 confirmed H1 ×5;
    /// DSPARK-POSTMORTEM-20260820.md B0 default-flip plan).
    pub strategy_dspark: bool,
    /// Explicit top-level `is_causal` from config.json (z-lab reference: an explicit
    /// value OVERRIDES the per-layer-type default). The DFlash2 q38 checkpoint carries
    /// `"is_causal": false` — every sliding layer is NON-causal with a symmetric
    /// +/-2048 window (model.py `_attention_mask`). None = key absent (historical
    /// exports; the windowless-assert arm keeps handling those byte-identically).
    pub is_causal: Option<bool>,
}

impl DflashCfg {
    /// Trailing rows the drafter can still observe: `sliding_window + block_size`, saturating.
    /// A drafter with no sliding layer loads `sliding_window = usize::MAX`, so this is
    /// `usize::MAX` for it: it reads every row. Every caller takes the window from here, so no
    /// plain sum on the sentinel can wrap (memra#1159).
    pub fn window_rows(&self) -> usize {
        self.sliding_window.saturating_add(self.block_size)
    }
}

pub struct DflashLayer {
    pub wq: GpuTensor,           // [nh*hd, hidden] row-major (out_f rows)
    pub wk: GpuTensor,           // [nkv*hd, hidden]
    pub wv: GpuTensor,           // [nkv*hd, hidden]
    pub wo: GpuTensor,           // [hidden, nh*hd]
    pub w_gate: GpuTensor,       // [n_ff, hidden]
    pub w_up: GpuTensor,         // [n_ff, hidden]
    pub w_down: GpuTensor,       // [hidden, n_ff]
    pub ln_in: CudaSlice<f32>,   // [hidden]
    pub ln_post: CudaSlice<f32>, // [hidden]
    pub q_norm: CudaSlice<f32>,  // [hd]
    pub k_norm: CudaSlice<f32>,  // [hd]
}

/// Synchronized allocation diagnostics under the existing allocation trace instrument.
pub fn trace_allocation_phase(e: &Engine, phase: &str) -> Result<(), Box<dyn std::error::Error>> {
    if !crate::alloc_trace_on() {
        return Ok(());
    }
    e.stream().synchronize()?;
    let (free, total) = e.ctx().mem_get_info()?;
    let (reserved, used) = e.pool_reserved_used();
    eprintln!(
        "[dflash-alloc] phase={phase} driver_free_bytes={free} driver_total_bytes={total} pool_reserved_bytes={reserved} pool_used_bytes={used} graph_pool_bytes={}",
        e.device_graph_mem_reserved()
    );
    Ok(())
}

fn hash_f32_bits(hash: &mut Sha256, values: &[f32]) {
    let mut bytes = [0u8; 16384];
    for part in values.chunks(4096) {
        for (value, dst) in part.iter().zip(bytes.chunks_exact_mut(4)) {
            dst.copy_from_slice(&value.to_bits().to_le_bytes());
        }
        hash.update(&bytes[..part.len() * 4]);
    }
}

#[derive(Default)]
struct DflashPrimeOracle {
    taps: Sha256,
    features: Sha256,
    positions: Sha256,
}

impl DflashPrimeOracle {
    fn record(
        &mut self,
        e: &Engine,
        taps: &CudaSlice<f32>,
        features: &CudaSlice<f32>,
        positions: &[i32],
    ) -> Result<(), Box<dyn std::error::Error>> {
        hash_f32_bits(&mut self.taps, &e.dtoh(taps)?);
        hash_f32_bits(&mut self.features, &e.dtoh(features)?);
        for pos in positions {
            self.positions.update(pos.to_le_bytes());
        }
        Ok(())
    }

    fn finish(
        self,
        e: &Engine,
        rows: usize,
        logits: &[f32],
        boundary: Option<&crate::spec::SpecBoundaryCapture>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut output = Sha256::new();
        hash_f32_bits(&mut output, logits);
        let mut cut = Sha256::new();
        if let Some(boundary) = boundary {
            hash_f32_bits(&mut cut, &boundary.logits);
        }
        eprintln!(
            "[dflash-oracle] rows={rows} taps={:x} features={:x} positions={:x} target_logits={:x} boundary_pos={} boundary_logits={:x} boundary_state={}",
            self.taps.finalize(),
            self.features.finalize(),
            self.positions.finalize(),
            output.finalize(),
            boundary.map_or(0, |b| b.pos),
            cut.finalize(),
            crate::prime_receipt::capture_digest(
                e,
                boundary.map(std::slice::from_ref).unwrap_or(&[])
            )?,
        );
        Ok(())
    }
}

fn ingest_tap_batch(
    e: &Engine,
    draft: &DflashDraft,
    dkv: &mut DflashKv,
    taps: &CudaSlice<f32>,
    positions: std::ops::Range<usize>,
    oracle: Option<&mut DflashPrimeOracle>,
) -> Result<(), Box<dyn std::error::Error>> {
    let rows = positions.len();
    let features = draft.ctx_features(e, taps, rows)?;
    let positions: Vec<i32> = positions.map(|pos| pos as i32).collect();
    if let Some(oracle) = oracle {
        oracle.record(e, taps, &features, &positions)?;
    }
    draft.ingest_ctx(e, dkv, &features, &positions, rows)
}

/// The production carry schedule, independent of device storage. Source offsets are
/// chunk-local; ingestion positions are absolute and batches span chunk/boundary cuts.
enum TapBatchOp {
    Copy {
        source: std::ops::Range<usize>,
        destination: usize,
    },
    Ingest(std::ops::Range<usize>),
}

struct TapBatchCarry {
    capacity: usize,
    pending: usize,
    next_position: usize,
}

impl TapBatchCarry {
    fn new(rows: usize, position: usize) -> Self {
        assert!(rows > 0);
        Self {
            capacity: rows.min(256),
            pending: 0,
            next_position: position,
        }
    }

    fn chunk<E>(
        &mut self,
        rows: usize,
        mut emit: impl FnMut(TapBatchOp) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut copied = 0;
        while copied < rows {
            let count = (self.capacity - self.pending).min(rows - copied);
            emit(TapBatchOp::Copy {
                source: copied..copied + count,
                destination: self.pending,
            })?;
            copied += count;
            self.pending += count;
            if self.pending == self.capacity {
                self.flush(&mut emit)?;
            }
        }
        Ok(())
    }

    fn flush<E>(&mut self, mut emit: impl FnMut(TapBatchOp) -> Result<(), E>) -> Result<(), E> {
        if self.pending > 0 {
            emit(TapBatchOp::Ingest(
                self.next_position..self.next_position + self.pending,
            ))?;
            self.next_position += self.pending;
            self.pending = 0;
        }
        Ok(())
    }
}

/// GPU adapter shared by cold and resumed serving. A partial final batch retains
/// the old physical FC input shape rather than exposing unused carry rows.
#[allow(clippy::too_many_arguments)]
fn apply_tap_batch_op(
    e: &Engine,
    draft: &DflashDraft,
    dkv: &mut DflashKv,
    batch: &mut CudaSlice<f32>,
    taps: Option<&CudaSlice<f32>>,
    width: usize,
    op: TapBatchOp,
    oracle: Option<&mut DflashPrimeOracle>,
) -> Result<(), Box<dyn std::error::Error>> {
    match op {
        TapBatchOp::Copy {
            source,
            destination,
        } => {
            // A copy reads the chunk the trunk just wrote; refuse by name if there is no
            // live chunk sink or the source lies past the rows it holds (a row read before
            // it is written), instead of panicking or reading a stale row.
            let Some(taps) = taps else {
                return Err("DFlash tap carry: copy requested with no live chunk sink (a tap row would be read before the trunk wrote it)".into());
            };
            if source.end * width > taps.len() {
                return Err(format!(
                    "DFlash tap carry: copy of rows {}..{} exceeds the {}-row chunk sink the trunk wrote",
                    source.start,
                    source.end,
                    taps.len() / width.max(1)
                )
                .into());
            }
            e.copy_view_into(
                batch,
                destination * width,
                &taps.slice(source.start * width..source.end * width),
                source.len() * width,
            )
        }
        TapBatchOp::Ingest(positions) => {
            let words = positions.len() * width;
            if words == batch.len() {
                ingest_tap_batch(e, draft, dkv, batch, positions, oracle)
            } else {
                let mut tail = e.uninit(words)?;
                e.copy_view_into(&mut tail, 0, &batch.slice(..words), words)?;
                ingest_tap_batch(e, draft, dkv, &tail, positions, oracle)
            }
        }
    }
}

pub struct DflashDraft {
    pub cfg: DflashCfg,
    pub layers: Vec<DflashLayer>,
    pub fc: GpuTensor,               // [hidden, n_taps*hidden]
    pub hidden_norm: CudaSlice<f32>, // [hidden]
    pub norm: CudaSlice<f32>,        // [hidden]
    /// DSpark semi-AR markov head (present in the repo-root checkpoint variant):
    /// draft logits at position k get + W2(W1[prev_realized_token]) — left-to-right
    /// within the block (the patch's _markov_semiar_sample_block semantics, greedy).
    /// w1 = raw bf16 [V, rank] (row-gathered by device token id); w2 = q8_0 [rank->V].
    pub markov: Option<MarkovHead>,
    /// DSpark accept-rate head (trained with confidence loss). sglang's DSPARK planner
    /// consumes it to SIZE VERIFY WINDOWS (cumprod survival — v0.5.16 headline; the
    /// earlier "reference serving loop never consumes it" note matched SpecForge's
    /// legacy spec_generate only). memra schedules with it under
    /// `MEMRA_DSPARK_VT=confidence` (the H4 fix, DSPARK-POSTMORTEM-20260820.md:
    /// per-round verify window from cumprod survival, `dspark_confidence_vt`) and
    /// keeps it census+parity-only under the default ladder. Host-resident (5k floats).
    pub confidence: Option<ConfidenceHead>,
    /// YaRN rope (q38 arm-a inherits the target's rope_parameters: rope_type yarn,
    /// factor 32, original 8192, beta 32/1). ff = per-dim divisors for rope_neox_ff
    /// (effective inv_freq_j = base^(-2j/d)/ff[j] = the HF-yarn remapped frequency,
    /// verified vs Qwen3RotaryEmbedding to 1.6e-7), mscale = attention_scaling
    /// (0.1*ln(factor)+1) applied to q/k post-rope — cos/sin scaling distributes onto
    /// the rotated vector exactly. None = plain rope (gemma/z-lab drafters).
    pub rope_yarn: Option<(CudaSlice<f32>, f32)>,
    /// DFlash2 head (z-lab `DFlash2DraftModel`, DFLASH2-EVAL-20260820.md): grouped
    /// dynamic causal convs around EVERY sublayer + the candidate path selector that
    /// replaces the markov chain. A DISTINCT semantic program from the DSpark head
    /// (no-generic-support law): present iff config `architectures` names
    /// `DFlash2DraftModel`, and then ALL 23 family tensors are REQUIRED — loading the
    /// 58 backbone tensors alone computes an untrained model (the census trap).
    pub dflash2: Option<Dflash2Head>,
}

/// One `GroupedDynamicCausalConv` module (reference model.py): a causal 2-tap
/// depthwise conv over the BLOCK rows (block-local — row 0 zero-pads its missing
/// predecessor; stateless across rounds), with per-position dynamic per-group
/// coefficients projected from the module INPUT. `prepare` convolves the sublayer
/// input with base_kernel[0] + dyn half 0; `finish` convolves the sublayer OUTPUT
/// with base_kernel[1] + dyn half 1 (both dyn halves come from the SAME projection
/// of the pre-conv input).
pub struct Dflash2Conv {
    /// base_kernel [2, k, hidden] flattened f32 (half-major: prepare then finish).
    pub base: CudaSlice<f32>,
    /// kernel_projection.weight [2*k*groups, hidden] (row layout = view(2, k, groups)).
    pub proj: GpuTensor,
}

pub struct Dflash2Head {
    pub attn_conv: Vec<Dflash2Conv>, // per layer
    pub mlp_conv: Vec<Dflash2Conv>,  // per layer
    /// candidate_selector.hidden_projection.weight [rank, hidden].
    pub hidden_proj: GpuTensor,
    /// Codebooks [V, rank] raw bf16, HOST-resident: the walk gathers ~1+16 rows per
    /// draft slot (~70KB/round) — host math beside the round's existing chain dtoh,
    /// no device residency for 2x127MB tables. Checkpoint quirk: stored WITHOUT the
    /// `.weight` suffix (reference from_pretrained installs a key_mapping).
    pub pred_codebook: Vec<u8>,
    pub succ_codebook: Vec<u8>,
    pub rank: usize,       // selector_rank 256
    pub top_k: usize,      // selector_top_k 16
    pub conv_k: usize,     // conv_kernel_size 2
    pub group_size: usize, // conv_group_size 16
    pub vocab: usize,      // codebook rows (248320)
}

/// Resolve the named DFlash weight program. Keep this separate from loading so a typo cannot
/// silently select q8 and invalidate a performance/default receipt.
fn dflash_precision(raw: Option<&str>) -> Result<&str, String> {
    let prec = raw.unwrap_or("q4");
    match prec {
        "q4" | "q8" | "mixed" | "bf16" | "fc" => Ok(prec),
        other => Err(format!(
            "MEMRA_DFLASH_PREC={other:?}: want q4, q8, mixed, bf16, or fc \
             (q5 was measured defective and is not a serving mode)"
        )),
    }
}

/// One bf16 codebook row -> f32 (exact widening).
fn cb_row(cb: &[u8], tok: usize, rank: usize) -> Vec<f32> {
    bf16_to_f32(&cb[tok * rank * 2..(tok + 1) * rank * 2])
}

/// The per-row top-k selector's EXHAUSTED-SLOT sentinel. `topk_rows_f32` and its sharded twin
/// (`cu/kernels.cu`) fill a slot they could not fill with `0xffffffff`: a row with fewer than
/// `k` FINITE values — in practice an all-NaN logits row, since every comparison against NaN
/// is false and a NaN therefore never enters a candidate list.
pub const TOPK_EMPTY_SLOT: u32 = u32::MAX;

/// Refuse a candidate buffer the selector could not fill (memra#95).
///
/// A sentinel row reaching the walk means the DRAFT LOGITS were not a number, which is a
/// broken invariant upstream (memra#95: a restored full-cover glm5 session read its drafter
/// ctx KV on a pp stage stream before the caller's import had landed). Two reasons this is a
/// guard at the proposal seam and not a clamp:
///
/// * clamping would silently draft a wrong token, and the drafts feed the verify batch — a
///   worse outcome than any failure, per the exactness law;
/// * the walk's own `assert!(c < vocab)` is the last line of defence inside a PURE function,
///   and it kills the GPU WORKER THREAD, which is fleet-fatal (one respawn, then
///   the process exits and every in-flight session on the box dies). Returning `Err` here
///   fails ONE request instead, the same trade `crate::spec::guard_vocab_token` makes for the
///   native-MTP chain's sentinel (memra#87). The assert stays where it is.
///
/// `bound` is the selector's own column space: the `n_vocab` the caller handed `topk_rows`,
/// which on a trimmed FR-Spec head is the trim's rank count and on a full head is the target
/// vocabulary. Checked BEFORE any d2t remap, because remapping a sentinel would index the map
/// out of bounds and panic before the walk is ever reached; the map is pre-checked to cover
/// `n_vocab`, so passing this bound also proves the remap safe.
///
/// ASSUMES UNMASKED DRAFT LOGITS, which is what both proposal seams feed it today: `dl` is a
/// raw `matmul` output and constrained requests never take the spec route, so a row cannot
/// legitimately hold fewer than `top_k` finite values. A future masked-draft-logits arm would
/// have to revisit this, and would want a shorter round rather than a refusal.
///
/// NOTE THE SCOPE: both proposal seams are shared with the LIVE dspark/q38 serve arm, not
/// only the flagged glm5 restore. This changes that route's failure mode too, from a
/// fleet-fatal worker panic to one refused request. That is the intended direction, and it
/// is the only behaviour change outside the default-OFF flag.
pub fn dflash2_guard_candidates(cand: &[u32], bound: usize, ctx: &str) -> Result<(), String> {
    for (i, &c) in cand.iter().enumerate() {
        if c as usize >= bound {
            let why = if c == TOPK_EMPTY_SLOT {
                " (the top-k selector's exhausted-slot sentinel: the draft logits row carried \
                   fewer than top_k finite values, i.e. it was NaN)"
            } else {
                ""
            };
            return Err(format!(
                "{ctx}: DFlash2 candidate slot {i} is {c}, outside the selector's {bound} \
                 columns{why}"
            ));
        }
    }
    Ok(())
}

/// Greedy selector walk (reference `CandidateSelector.select` at T=0): per draft
/// slot p, score(k) = unary[p,k] + <pred_codebook[prev] .* hidden_proj_row[p],
/// succ_codebook[cand[p,k]]>, argmax over the top-k candidate set; the CHOSEN
/// candidate seeds the next slot (sequential — the chain is the semantics, not an
/// optimization). Host math (~nd*k*rank fused ops per round) over host-resident bf16
/// codebooks; ties break to the LOWEST k (torch argmax convention). Pure so the
/// selector semantics are CPU-gateable.
///
/// `unary`/`cand`: [nd, top_k] row-major; `hproj`: [nd, rank] row-major.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_walk_greedy(
    pred_codebook: &[u8],
    succ_codebook: &[u8],
    vocab: usize,
    rank: usize,
    top_k: usize,
    unary: &[f32],
    cand: &[u32],
    hproj: &[f32],
    anchor: u32,
    nd: usize,
) -> Vec<u32> {
    dflash2_walk_greedy_q(
        pred_codebook,
        succ_codebook,
        vocab,
        rank,
        top_k,
        unary,
        cand,
        hproj,
        anchor,
        nd,
    )
    .0
}

/// [`dflash2_walk_greedy`] with the per-slot CONFIDENCE recorded (lane/glm5-loop-port,
/// 2026-08-30): q[p] = softmax over the slot's candidate-set scores at T=1, of the chosen
/// candidate — the greedy twin of `dflash2_walk_sampled`'s recorded `q_chosen` (same
/// statistic family the owner's "take only high confidence offers" tau gate thresholds on
/// the dspark route). The argmax selection is UNCHANGED (q is bookkeeping over the same
/// scores, ~top_k exps per slot on host), so every existing greedy caller is byte-identical
/// through the delegating wrapper. Pure, CPU-gateable like its siblings.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_walk_greedy_q(
    pred_codebook: &[u8],
    succ_codebook: &[u8],
    vocab: usize,
    rank: usize,
    top_k: usize,
    unary: &[f32],
    cand: &[u32],
    hproj: &[f32],
    anchor: u32,
    nd: usize,
) -> (Vec<u32>, Vec<f32>) {
    let (kk, r) = (top_k, rank);
    assert_eq!(unary.len(), nd * kk, "walk: unary shape");
    assert_eq!(cand.len(), nd * kk, "walk: candidate shape");
    assert_eq!(hproj.len(), nd * r, "walk: hidden-projection shape");
    let mut path = Vec::with_capacity(nd);
    let mut q_chosen = Vec::with_capacity(nd);
    let mut prev = anchor;
    for p in 0..nd {
        assert!(
            (prev as usize) < vocab,
            "walk: predecessor token {prev} outside codebook vocab {vocab}"
        );
        let pr = cb_row(pred_codebook, prev as usize, r);
        let hp = &hproj[p * r..(p + 1) * r];
        // gate = pred_row .* hidden_proj (shared across the candidate set)
        let gate: Vec<f32> = pr.iter().zip(hp).map(|(a, b)| a * b).collect();
        let mut scores = vec![0f32; kk];
        let (mut best, mut bi) = (f32::NEG_INFINITY, 0usize);
        for (k, s) in scores.iter_mut().enumerate() {
            let c = cand[p * kk + k] as usize;
            assert!(c < vocab, "walk: candidate {c} outside codebook vocab");
            let sr = cb_row(succ_codebook, c, r);
            let mut acc = unary[p * kk + k];
            for j in 0..r {
                acc += gate[j] * sr[j];
            }
            *s = acc;
            if acc > best {
                best = acc;
                bi = k;
            }
        }
        // Recorded confidence: softmax at T=1 over the candidate set (f64 accumulation,
        // the sampled walk's numeric discipline), of the argmaxed candidate.
        let mut z = 0f64;
        for &s in &scores {
            z += ((s - best) as f64).exp();
        }
        q_chosen.push(if z > 0.0 { (1.0 / z) as f32 } else { 1.0 });
        prev = cand[p * kk + bi];
        path.push(prev);
    }
    (path, q_chosen)
}

impl Dflash2Head {
    /// Greedy selector walk over this head's codebooks — see `dflash2_walk_greedy`.
    pub fn walk_greedy(
        &self,
        unary: &[f32],
        cand: &[u32],
        hproj: &[f32],
        anchor: u32,
        nd: usize,
    ) -> Vec<u32> {
        dflash2_walk_greedy(
            &self.pred_codebook,
            &self.succ_codebook,
            self.vocab,
            self.rank,
            self.top_k,
            unary,
            cand,
            hproj,
            anchor,
            nd,
        )
    }

    /// Greedy walk with the per-slot confidence recorded — see `dflash2_walk_greedy_q`.
    pub fn walk_greedy_q(
        &self,
        unary: &[f32],
        cand: &[u32],
        hproj: &[f32],
        anchor: u32,
        nd: usize,
    ) -> (Vec<u32>, Vec<f32>) {
        dflash2_walk_greedy_q(
            &self.pred_codebook,
            &self.succ_codebook,
            self.vocab,
            self.rank,
            self.top_k,
            unary,
            cand,
            hproj,
            anchor,
            nd,
        )
    }

    /// Sampled (T>0) selector walk — see `dflash2_walk_sampled`.
    #[allow(clippy::too_many_arguments)]
    pub fn walk_sampled(
        &self,
        unary: &[f32],
        cand: &[u32],
        hproj: &[f32],
        anchor: u32,
        nd: usize,
        temp: f32,
        uniforms: &mut dyn FnMut() -> f32,
    ) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        dflash2_walk_sampled(
            &self.pred_codebook,
            &self.succ_codebook,
            self.vocab,
            self.rank,
            self.top_k,
            unary,
            cand,
            hproj,
            anchor,
            nd,
            temp,
            uniforms,
        )
    }
}

/// AcceptRatePredictor: raw linear proj over [hidden ; markov_prev_embedding(rank)]
/// (with_markov=true on the q38 arm-a export) — output is the PRE-sigmoid scalar.
pub struct ConfidenceHead {
    pub w: Vec<f32>, // [in_dim]
    pub b: f32,
    pub in_dim: usize,
    pub with_markov: bool,
}

impl ConfidenceHead {
    /// Host dot: the PRE-sigmoid accept score for one draft slot. `hidden` = the
    /// drafter output row the slot is harvested from (the same row its logits use);
    /// `emb` = the markov `w1` row of the slot's PREVIOUS chain token (required iff
    /// `with_markov`) — the exact input contract the parity gate pins (prev ids =
    /// `[anchor, chain[..nd-1]]`, dspark_q38_parity.rs stage 5).
    pub fn raw_score(&self, hidden: &[f32], emb: Option<&[f32]>) -> f32 {
        let mut acc = self.b;
        for (w, x) in self.w.iter().zip(hidden) {
            acc += w * x;
        }
        if self.with_markov {
            let emb = emb.expect("with_markov confidence head scored without the markov embedding");
            debug_assert_eq!(hidden.len() + emb.len(), self.in_dim);
            for (w, x) in self.w[hidden.len()..].iter().zip(emb) {
                acc += w * x;
            }
        } else {
            debug_assert_eq!(hidden.len(), self.in_dim);
        }
        acc
    }
}

pub struct MarkovHead {
    pub w1_bf16: CudaSlice<u8>, // [V, rank] bf16 raw
    pub w2: GpuTensor,          // [rank -> V] q8_0
    pub rank: usize,
    pub vocab: usize,
}

/// Draft-row harvest convention for DFlash-family block drafters
/// (darklanes research/deepseek-flash-20260818/DSPARK-POSTMORTEM-20260820.md).
///
/// The DFlash and DSpark SpecForge training strategies supervise DIFFERENT rows of the
/// same `[anchor, MASK x b-1]` block, so the row -> trunk-position mapping is a property
/// of the CHECKPOINT's training strategy, not of the loader:
///
/// - **Dflash** (mask-fill; z-lab dflash / SpecForge `OnlineDFlashModel`): row k is
///   trained to predict the token AT position anchor+k — "Labels: same-position
///   prediction", `weight_mask *= (pos_in_block > 0)` excludes the anchor row
///   (SpecForge `specforge/algorithms/common/dflash_family_model.py:453-472`).
///   Drafts = rows 1..b-1; the anchor row's output is untrained.
/// - **Dspark** (shifted; SpecForge `OnlineDSparkModel`, `training.strategy: dspark` —
///   the q38 arm-a export): row k is trained to predict the token at anchor+k+1, ALL
///   rows supervised INCLUDING the anchor row (`label_offsets = arange(1,
///   block_size+1)`, `dflash_family_model.py:816`). sglang's DSPARK worker — the stack
///   every arm-a bank number was measured on — harvests gamma = block_size drafts with
///   the anchor row's output as draft 1 (verified on the v0.5.17 eval-pin tag:
///   `dspark_components/dspark_draft.py:248,260,318`; `dspark_config.py:269`).
///
/// Mismatching the convention verifies every slot against a position the row was never
/// trained for — the q38 accept collapse (2.9 -> 1.43) in the postmortem.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DsparkHarvest {
    /// mask-fill: drafts = rows 1..b-1, row k fills position anchor+k.
    Dflash,
    /// shifted: drafts = rows 0..b-1, row k predicts position anchor+k+1.
    Dspark,
}

impl DsparkHarvest {
    /// The non-DFlash2 resolution [`Self::for_draft`] serves: explicit
    /// `MEMRA_DSPARK_HARVEST={dflash|dspark}` wins (unknown values REFUSE loudly — a typo
    /// silently reverting the convention would re-open the postmortem's misalignment); UNSET
    /// defers to the CHECKPOINT's own training-strategy census — the owner-ratified default
    /// flip (2026-08-20, after B1 confirmed H1 interleaved ×5 on serving-class hardware:
    /// accept 1.38→2.41 agentic / 1.53→3.66 math, E2E ALL EXACT both arms). Strategy-keyed,
    /// not env-keyed, per the B0 plan: a DSPARK-strategy export harvests shifted (all-rows),
    /// a mask-fill export keeps the historical dflash arm byte-identical.
    pub fn resolve_value(v: Option<&str>, strategy_dspark: bool) -> Self {
        match v {
            None | Some("") => {
                if strategy_dspark {
                    DsparkHarvest::Dspark
                } else {
                    DsparkHarvest::Dflash
                }
            }
            set => Self::from_env_value(set),
        }
    }

    /// ENV-ONLY parser (no checkpoint census): unset = `Dflash`, the historical arm.
    /// Kept for the explicit-value path of [`Self::resolve_value`] and the seam tests;
    /// round arms resolve through [`Self::for_draft`] so the default stays strategy-keyed.
    pub fn from_env_value(v: Option<&str>) -> Self {
        match v {
            None | Some("") | Some("dflash") => DsparkHarvest::Dflash,
            Some("dspark") => DsparkHarvest::Dspark,
            Some(other) => panic!(
                "MEMRA_DSPARK_HARVEST={other}: unknown harvest convention (dflash|dspark); \
                 refusing — a wrong convention verifies every draft slot against a position \
                 the drafter row was not trained for (DSPARK-POSTMORTEM-20260820.md)"
            ),
        }
    }

    /// Resolve the harvest convention for a LOADED drafter — FAMILY-keyed first, then
    /// STRATEGY-keyed (v0.100 train merge of the two ratified keyings):
    /// - DFlash2 is a mask-fill-family drafter by construction (reference
    ///   `dflash_generate` harvests rows `1-verify_size:`; the card says "block size 8
    ///   (7 draft tokens per verification step)" — DFLASH2-EVAL-20260820.md §3). An env
    ///   value that CONTRADICTS the census REFUSES rather than silently re-keying the
    ///   round.
    /// - Every other checkpoint rides [`Self::resolve_value`]: explicit env wins (typos
    ///   refuse loudly), unset defers to the checkpoint's own training-strategy census
    ///   (the owner-ratified 2026-08-20 default flip).
    ///
    /// This is the served resolution: every round arm calls it.
    pub fn for_draft(draft: &DflashDraft) -> Self {
        Self::for_family_value(
            draft.dflash2.is_some(),
            std::env::var("MEMRA_DSPARK_HARVEST").ok().as_deref(),
            draft.cfg.strategy_dspark,
        )
    }

    pub fn for_family_value(is_dflash2: bool, env: Option<&str>, strategy_dspark: bool) -> Self {
        if is_dflash2 {
            if env == Some("dspark") {
                panic!(
                    "MEMRA_DSPARK_HARVEST=dspark with a DFlash2 checkpoint: DFlash2 \
                     is mask-fill (b-1 drafts, anchor row is not a draft — reference \
                     dflash_generate rows 1-verify_size:); the shifted harvest would \
                     verify every slot one position early. Refusing (census-keyed, \
                     not env-keyed)."
                );
            }
            return DsparkHarvest::Dflash;
        }
        Self::resolve_value(env, strategy_dspark)
    }

    /// Manifest/serialized name (the oracle geometry manifest's `harvest` field).
    pub fn name(self) -> &'static str {
        match self {
            DsparkHarvest::Dflash => "dflash",
            DsparkHarvest::Dspark => "dspark",
        }
    }

    pub fn from_name(v: &str) -> Option<Self> {
        match v {
            "dflash" => Some(DsparkHarvest::Dflash),
            "dspark" => Some(DsparkHarvest::Dspark),
            _ => None,
        }
    }

    /// First drafter OUTPUT row consumed as a draft candidate.
    pub fn first_row(self) -> usize {
        match self {
            DsparkHarvest::Dflash => 1,
            DsparkHarvest::Dspark => 0,
        }
    }

    /// Drafted tokens harvested per round from a `b`-row block.
    pub fn n_drafts(self, b: usize) -> usize {
        match self {
            DsparkHarvest::Dflash => b - 1,
            DsparkHarvest::Dspark => b,
        }
    }

    /// The position offset (relative to the round anchor at the block's row 0) that
    /// drafter output row `row` is TRAINED to predict under this convention.
    pub fn trained_offset_of_row(self, row: usize) -> usize {
        match self {
            DsparkHarvest::Dflash => row,
            DsparkHarvest::Dspark => row + 1,
        }
    }
}

/// Checkpoint training-strategy census over the raw config.json text (the loader's
/// minimal-extractor idiom — no json dep in-tree). TRUE iff the export declares the
/// DSPARK strategy: `architectures` naming a DSpark model class (`Qwen3DSparkModel`,
/// the SpecForge OnlineDSparkModel export form) or `dflash_config.projector_type ==
/// "dspark"`. z-lab / OnlineDFlashModel mask-fill exports carry neither signal. Pure,
/// so the census is testable against config fragments without files.
pub fn dspark_strategy_census(txt: &str) -> bool {
    let arch = txt
        .find("\"architectures\"")
        .and_then(|i| {
            let rest = &txt[i..];
            let a = rest.find('[')?;
            let b = rest.find(']')?;
            Some(rest[a..b].contains("DSpark"))
        })
        .unwrap_or(false);
    let proj = txt
        .find("\"projector_type\"")
        .map(|i| {
            let rest = &txt[i..];
            let after = rest.find(':').map(|c| &rest[c + 1..]).unwrap_or("");
            after.trim_start().starts_with("\"dspark\"")
        })
        .unwrap_or(false);
    arch || proj
}

/// Accepted-prefix length of a round's candidates against the trunk's verify argmaxes:
/// `cand[0]` = the round anchor (already decided), `cand[1..]` = the drafts;
/// `vam[j]` = the trunk's argmax prediction for position anchor+j+1. Returns m =
/// number of accepted drafts (`cand[1..=m]` committed, `vam[m]` becomes the next
/// anchor). Pure so the harvest-alignment fixture can exercise it CPU-side.
pub fn dspark_accept_prefix(cand: &[u32], vam: &[u32], vt: usize) -> usize {
    let mut m = 0usize;
    while m < vt - 1 && cand[m + 1] == vam[m] {
        m += 1;
    }
    m
}

/// Verify-window policy for the dspark round (H4, DSPARK-POSTMORTEM-20260820.md §3).
///
/// B2 measured the structural fork: the fixed full-block window (vt=8) buys 95–100%
/// of the sglang accept bank but LOSES wall speed to the reactive ladder everywhere
/// except math — at 0.2–0.5 slot rates, full-block verify pays 5–6 empty rows per
/// round. The confidence policy is the mechanism both leading engines schedule with
/// (sglang v0.5.16 `dspark_planner.py` cumprod survival; vLLM #47808): size EACH
/// round's window from the drafter's own trained accept-rate head, so windows open
/// on confident streaks (math/code) and shrink on bursty text without a 4-round
/// ladder climb.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum DsparkVtPolicy {
    /// The shipped reactive ladder: `vt = ladder_vt(m, vt_cap)` per round
    /// (`MEMRA_DFLASH_ADAPT=0` pins vt at `vt_cap` = the fixed-window arm).
    Ladder,
    /// `MEMRA_DSPARK_VT=confidence`: per-round window from cumulative survival
    /// (`prod p_j >= tau`) of the accept-rate head's sigmoid scores (default tau 0.5)
    /// or DFlash2's pre-sample selector top-1 probabilities (default tau 0.25).
    Confidence { tau: f32 },
    /// `MEMRA_DSPARK_VT=confidence-slot`: submit the longest draft prefix whose
    /// every slot clears `tau` (default 0.5) on the accept-rate head's sigmoid or
    /// DFlash2's pre-sample selector top-1 probability.
    ConfidenceSlot { tau: f32 },
}

impl DsparkVtPolicy {
    /// Default cumulative survival threshold for DFlash2 selector-confidence verify
    /// window sizing (`MEMRA_DSPARK_VT` unset or `confidence` without `MEMRA_DSPARK_VT_TAU`).
    pub const DFLASH2_DEFAULT_TAU: f32 = 0.25;

    /// The served resolution for a checkpoint with an optional external accept-rate head
    /// (preserves the original single-bool signature for existing callers and tests).
    pub fn resolve(has_confidence_head: bool) -> Self {
        Self::resolve_for_draft(has_confidence_head, false)
    }

    /// The served resolution for any DSpark/DFlash checkpoint under a hardware package profile:
    /// - Explicit `MEMRA_DSPARK_VT={ladder|confidence|confidence-slot}` always wins
    ///   (unknown values refuse loudly).
    /// - Unset with an external accept-rate head resolves to `ConfidenceSlot { tau: 0.5 }`
    ///   (H4 default; `MEMRA_DSPARK_VT_TAU` overrides tau).
    /// - Unset on a head-less DFlash2 checkpoint follows `dflash2_policy` from the active
    ///   hardware profile (`SelectorQ { tau_milli: 250 }` in `memra-5090`; `Ladder` in
    ///   `memra-6k` and `memra-spark` until measured there).
    /// - Unset on a checkpoint with neither signal resolves to `Ladder`.
    pub fn resolve_for_profile(
        has_confidence_head: bool,
        has_dflash2: bool,
        dflash2_policy: memra_profile::Dflash2VerifyWindowPolicy,
    ) -> Self {
        Self::resolve_for_profile_value(
            std::env::var("MEMRA_DSPARK_VT").ok().as_deref(),
            std::env::var("MEMRA_DSPARK_VT_TAU").ok().as_deref(),
            std::env::var("MEMRA_DFLASH_ADAPT").ok().as_deref(),
            has_confidence_head,
            has_dflash2,
            dflash2_policy,
        )
    }

    pub fn resolve_for_draft(has_confidence_head: bool, has_dflash2: bool) -> Self {
        Self::resolve_for_profile(
            has_confidence_head,
            has_dflash2,
            memra_profile::Dflash2VerifyWindowPolicy::selector_q_025(),
        )
    }

    pub fn resolve_value(
        vt: Option<&str>,
        tau: Option<&str>,
        adapt: Option<&str>,
        has_confidence_head: bool,
    ) -> Self {
        Self::resolve_for_draft_value(vt, tau, adapt, has_confidence_head, false)
    }

    pub fn resolve_for_draft_value(
        vt: Option<&str>,
        tau: Option<&str>,
        adapt: Option<&str>,
        has_confidence_head: bool,
        has_dflash2: bool,
    ) -> Self {
        Self::resolve_for_profile_value(
            vt,
            tau,
            adapt,
            has_confidence_head,
            has_dflash2,
            memra_profile::Dflash2VerifyWindowPolicy::selector_q_025(),
        )
    }

    pub fn resolve_for_profile_value(
        vt: Option<&str>,
        tau: Option<&str>,
        adapt: Option<&str>,
        has_confidence_head: bool,
        has_dflash2: bool,
        dflash2_policy: memra_profile::Dflash2VerifyWindowPolicy,
    ) -> Self {
        let default_cum_tau = if !has_confidence_head && has_dflash2 {
            dflash2_policy.tau().unwrap_or(Self::DFLASH2_DEFAULT_TAU)
        } else {
            0.5
        };
        match vt {
            None | Some("") => {
                if adapt == Some("0") {
                    DsparkVtPolicy::Ladder
                } else if has_confidence_head {
                    // The ratified H4 default rides the same tau parse as the explicit arm.
                    Self::from_env_value_with_default(Some("confidence-slot"), tau, adapt, 0.5)
                } else if has_dflash2 {
                    match dflash2_policy {
                        memra_profile::Dflash2VerifyWindowPolicy::Ladder => DsparkVtPolicy::Ladder,
                        memra_profile::Dflash2VerifyWindowPolicy::SelectorQ { .. } => {
                            Self::from_env_value_with_default(
                                Some("confidence"),
                                tau,
                                adapt,
                                default_cum_tau,
                            )
                        }
                    }
                } else {
                    DsparkVtPolicy::Ladder
                }
            }
            set => Self::from_env_value_with_default(set, tau, adapt, default_cum_tau),
        }
    }

    /// ENV-ONLY parser (no head census): unset = `Ladder`. Kept for the explicit-value
    /// path of [`Self::resolve_value`] and the policy-gate tests; round arms resolve
    /// through [`Self::resolve_for_draft`] so the default stays checkpoint-census-keyed.
    pub fn from_env_value(vt: Option<&str>, tau: Option<&str>, adapt: Option<&str>) -> Self {
        Self::from_env_value_with_default(vt, tau, adapt, 0.5)
    }

    fn from_env_value_with_default(
        vt: Option<&str>,
        tau: Option<&str>,
        adapt: Option<&str>,
        default_cum_tau: f32,
    ) -> Self {
        match vt {
            None | Some("") | Some("ladder") => DsparkVtPolicy::Ladder,
            Some(mode @ ("confidence" | "confidence-slot")) => {
                if adapt == Some("0") {
                    panic!(
                        "MEMRA_DSPARK_VT={mode} together with MEMRA_DFLASH_ADAPT=0 is \
                         contradictory (a pinned fixed window vs a per-round confidence \
                         window); unset one — refuse-on-ambiguity"
                    );
                }
                let default_tau = if mode == "confidence" {
                    default_cum_tau
                } else {
                    0.5
                };
                let tau = tau
                    .map(|t| {
                        t.parse::<f32>()
                            .unwrap_or_else(|_| panic!("MEMRA_DSPARK_VT_TAU={t}: not a float"))
                    })
                    .unwrap_or(default_tau);
                assert!(
                    tau > 0.0 && tau < 1.0,
                    "MEMRA_DSPARK_VT_TAU={tau}: confidence threshold must be in (0,1)"
                );
                if mode == "confidence" {
                    DsparkVtPolicy::Confidence { tau }
                } else {
                    DsparkVtPolicy::ConfidenceSlot { tau }
                }
            }
            Some(other) => panic!(
                "MEMRA_DSPARK_VT={other}: unknown verify-window policy \
                 (ladder|confidence|confidence-slot); refusing — a wrong policy \
                 silently reverts the H4 arm (DSPARK-POSTMORTEM-20260820.md)"
            ),
        }
    }

    /// True for every confidence-scheduled arm (accept-rate head or DFlash2 selector-q).
    pub fn is_confidence(&self) -> bool {
        !matches!(self, DsparkVtPolicy::Ladder)
    }

    /// Size this round's verify window from the head's pre-sigmoid slot scores.
    /// `None` under the ladder (the caller keeps its carried vt).
    pub fn size_window(&self, raws: &[f32], vt_cap: usize) -> Option<usize> {
        match *self {
            DsparkVtPolicy::Ladder => None,
            DsparkVtPolicy::Confidence { tau } => Some(dspark_confidence_vt(raws, tau, vt_cap)),
            DsparkVtPolicy::ConfidenceSlot { tau } => {
                Some(dspark_slot_confidence_vt(raws, tau, vt_cap))
            }
        }
    }

    /// Size this round's verify window from per-slot probabilities in `[0, 1]`
    /// (DFlash2 candidate-selector top-1 softmax mass).
    /// `None` under the ladder (the caller keeps its carried vt).
    pub fn size_window_probs(&self, probs: &[f32], vt_cap: usize) -> Option<usize> {
        match *self {
            DsparkVtPolicy::Ladder => None,
            DsparkVtPolicy::Confidence { tau } => Some(dflash2_selector_cum_vt(probs, tau, vt_cap)),
            DsparkVtPolicy::ConfidenceSlot { tau } => {
                Some(dflash2_selector_slot_vt(probs, tau, vt_cap))
            }
        }
    }
}

/// DFlash2 selector-confidence cumulative survival window sizing: `probs[k]` is the
/// pre-sample top-1 softmax probability of draft slot `k` (identical to `q_chosen[k]`
/// on greedy rounds; row max of `q_rows[k]` on sampled rounds so truncation stays
/// independent of the sampled token at slot `k` and Leviathan/Chen rejection sampling
/// stays distribution-exact). Keeps leading draft slots while `prod_{j<=k} probs[j] >= tau`,
/// returning `vt = (1 + kept).clamp(2, vt_cap)`.
pub fn dflash2_selector_cum_vt(probs: &[f32], tau: f32, vt_cap: usize) -> usize {
    let mut surv = 1.0f32;
    let mut kept = 0usize;
    for &p in probs {
        surv *= p;
        if surv < tau {
            break;
        }
        kept += 1;
    }
    (1 + kept).clamp(2, vt_cap.max(2))
}

/// DFlash2 selector-confidence per-slot prefix window sizing (`MEMRA_DSPARK_VT=confidence-slot`):
/// keeps the longest draft prefix whose every slot satisfies `probs[k] >= tau`, returning
/// `vt = (1 + kept).clamp(2, vt_cap)`.
pub fn dflash2_selector_slot_vt(probs: &[f32], tau: f32, vt_cap: usize) -> usize {
    let mut kept = 0usize;
    for &p in probs {
        if p < tau {
            break;
        }
        kept += 1;
    }
    (1 + kept).clamp(2, vt_cap.max(2))
}

/// Extract per-slot peak proposal probability (`max_k q_rows[p, k]`) from DFlash2's
/// sampled selector walk output `[nd, top_k]`. Because row `p` depends only on the
/// prefix tokens `0..p-1` and not on the token sampled at slot `p`, gating verify
/// length on this vector preserves exact target sampling distribution at `T > 0`.
pub fn dflash2_sampled_max_probs(q_rows: &[f32], nd: usize, top_k: usize) -> Vec<f32> {
    assert_eq!(q_rows.len(), nd * top_k, "dflash2 q_rows shape mismatch");
    let mut out = Vec::with_capacity(nd);
    for p in 0..nd {
        let row = &q_rows[p * top_k..(p + 1) * top_k];
        let mx = row.iter().copied().fold(0.0f32, f32::max);
        out.push(mx);
    }
    out
}

/// H4 window sizing (the sglang-planner/vLLM-#47808 mechanism, thresholded): `raws[k]`
/// = the accept-rate head's PRE-sigmoid score for draft slot k+1; survival
/// `S_k = prod_{j<=k} sigmoid(raws[j])`; the window keeps leading slots while
/// `S_k >= tau`. Returns `vt` = 1 (anchor) + kept drafts, clamped to `[2, vt_cap]`:
/// the draft forward is already paid, so at least one draft rides every verify — one
/// extra verify row costs less than a guaranteed empty round. Pure, so the policy's
/// knee is testable CPU-side like `dspark_accept_prefix`.
pub fn dspark_confidence_vt(raws: &[f32], tau: f32, vt_cap: usize) -> usize {
    let mut surv = 1.0f32;
    let mut kept = 0usize;
    for &r in raws {
        surv *= 1.0 / (1.0 + (-r).exp());
        if surv < tau {
            break;
        }
        kept += 1;
    }
    (1 + kept).clamp(2, vt_cap.max(2))
}

/// Owner-directive arm (2026-08-20, "take only high confidence offers"): keep the
/// longest draft PREFIX whose EVERY slot clears `tau` on its own sigmoid — truncate
/// at the first sub-threshold slot, so the low-confidence tail (B2 measured 0.2–0.5
/// slot rates at depth) never enters verify. Prefix truncation is forced by the
/// accept rule anyway (`dspark_accept_prefix` stops at the first miss — a kept slot
/// after a dropped one could never commit); the policy fork vs `dspark_confidence_vt`
/// is only the stopping statistic (per-slot marginal vs cumulative survival). Same
/// floor/cap contract.
pub fn dspark_slot_confidence_vt(raws: &[f32], tau: f32, vt_cap: usize) -> usize {
    let mut kept = 0usize;
    for &r in raws {
        let p = 1.0 / (1.0 + (-r).exp());
        if p < tau {
            break;
        }
        kept += 1;
    }
    (1 + kept).clamp(2, vt_cap.max(2))
}

/// The reactive ladder's next verify width (the MTP accepted+1 recipe): one row past
/// this round's `m` accepted drafts plus the anchor, floored at 3 and capped at
/// `vt_cap`. The floor never rises above the cap: `vt_cap` is 2 under
/// `MEMRA_DFLASH_VERIFY_T=2` or a one-draft block, and `Ord::clamp` panics when its
/// lower bound exceeds its upper bound.
pub fn ladder_vt(m: usize, vt_cap: usize) -> usize {
    (m + 2).clamp(vt_cap.min(3), vt_cap)
}

// ================= SAMPLED ADMISSION (T>0) — lane/dspark-sampled-admission-20260820 =====
// True rejection sampling for the dspark route (mystery A of DSPARK-POSTMORTEM-20260820):
// draft slot j is DRAWN from a recorded proposal distribution q_j, the trunk's verify column
// arbitrates with the Leviathan/Chen rule (accept x_j while u_j*q_j(x_j) < p_j(x_j); on
// reject resample from norm(max(0, p-q)); on full accept the bonus ~ p at the last column),
// so the committed stream's distribution equals trunk-only sampling from the FILTERED target
// p — the same contract the frspec/MTP route ships (spec.rs sampled accept walk; kernels
// oracled by sample_check). T==0/None keeps every greedy path byte-identical (the exactness
// instrument and the kill-switch are the same code).
//
// Two proposal families, each recording the TRUE distribution its drafts were drawn from:
// - Rows (dspark/dflash strategy checkpoints): per-slot FILTERED softmax of the draft-logits
//   row — markov-corrected in place when the head is present (the sglang DSPARK worker's
//   "chain rejection sampling over markov-corrected draft probs"), plain rows otherwise
//   (the z-lab reference's independent-row T>0 arm).
// - Selector (DFlash2): the candidate-path selector's per-slot softmax over its top-k
//   candidate set at temperature ONLY — the reference applies no top-k/top-p to selector
//   scores (z-lab model.py `CandidateSelector.select`: `_sampling_probs(scores, temperature)`
//   with default filters) — with the candidate-set residual (`scatter_add_` of -q, clamped).

/// Rejection-sampling prefix walk: accept draft j while `u_j * q_j < p_j` (strict, f64 —
/// byte-identical to the frspec accept test). `p`/`q` are the FILTERED target/proposal
/// probabilities of the drafted tokens; `u` the per-slot uniforms. Pure so the composition
/// gate can pin the rule on CPU.
pub fn rejection_accept_len(p: &[f32], q: &[f32], u: &[f32]) -> usize {
    assert!(
        q.len() >= p.len() && u.len() >= p.len(),
        "accept walk shape"
    );
    let mut m = 0usize;
    while m < p.len() && (u[m] as f64) * (q[m] as f64) < p[m] as f64 {
        m += 1;
    }
    m
}

/// Sampled selector walk (reference `CandidateSelector.select`, temperature>0 arm): per
/// draft slot the pair scores over the top-k candidate set become a softmax at `temp`
/// (temperature ONLY — the reference passes no top-k/top-p here), one uniform draws the
/// candidate (fixed-order CDF walk), and the CHOSEN candidate seeds the next slot exactly
/// like the greedy chain. Returns (path, q_chosen[nd], q_rows[nd*top_k]) — q_rows are the
/// recorded per-slot candidate probabilities (the residual's `scatter_add_` input), and
/// q_chosen[j] == q_rows[j*top_k + chosen_j] is the accept-test q. Pure (uniforms injected)
/// so the T->0 limit, the chain conditioning, and the recorded-q contract are CPU-gateable.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_walk_sampled(
    pred_codebook: &[u8],
    succ_codebook: &[u8],
    vocab: usize,
    rank: usize,
    top_k: usize,
    unary: &[f32],
    cand: &[u32],
    hproj: &[f32],
    anchor: u32,
    nd: usize,
    temp: f32,
    uniforms: &mut dyn FnMut() -> f32,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    assert!(
        temp > 0.0,
        "sampled walk is the T>0 arm; T=0 is walk_greedy"
    );
    let (kk, r) = (top_k, rank);
    assert_eq!(unary.len(), nd * kk, "walk: unary shape");
    assert_eq!(cand.len(), nd * kk, "walk: candidate shape");
    assert_eq!(hproj.len(), nd * r, "walk: hidden-projection shape");
    let mut path = Vec::with_capacity(nd);
    let mut q_chosen = Vec::with_capacity(nd);
    let mut q_rows = Vec::with_capacity(nd * kk);
    let mut prev = anchor;
    for p in 0..nd {
        assert!(
            (prev as usize) < vocab,
            "walk: predecessor token {prev} outside codebook vocab {vocab}"
        );
        let pr = cb_row(pred_codebook, prev as usize, r);
        let hp = &hproj[p * r..(p + 1) * r];
        let gate: Vec<f32> = pr.iter().zip(hp).map(|(a, b)| a * b).collect();
        let mut scores = vec![0f32; kk];
        for (k, s) in scores.iter_mut().enumerate() {
            let c = cand[p * kk + k] as usize;
            assert!(c < vocab, "walk: candidate {c} outside codebook vocab");
            let sr = cb_row(succ_codebook, c, r);
            let mut acc = unary[p * kk + k];
            for j in 0..r {
                acc += gate[j] * sr[j];
            }
            *s = acc;
        }
        // softmax over the candidate set at temp (f64 internals; recorded probs are the
        // f32 values the CDF walk actually samples from — recorded q IS the proposal).
        let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0f64;
        let ex: Vec<f64> = scores
            .iter()
            .map(|&s| {
                let e0 = (((s - mx) / temp) as f64).exp();
                z += e0;
                e0
            })
            .collect();
        let probs: Vec<f32> = ex.iter().map(|&e0| (e0 / z) as f32).collect();
        let u = uniforms() as f64;
        let mut acc = 0f64;
        // fp-residue fallback (u >= f32-accumulated mass, ~2^-24 events): the max-prob
        // candidate — never a zero-prob one (host_u01's range includes 1.0 exactly).
        let mut bi = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(k, _)| k)
            .unwrap_or(0);
        for (k, &pk) in probs.iter().enumerate() {
            acc += pk as f64;
            if u < acc {
                bi = k;
                break;
            }
        }
        prev = cand[p * kk + bi];
        path.push(prev);
        q_chosen.push(probs[bi]);
        q_rows.extend_from_slice(&probs);
    }
    (path, q_chosen, q_rows)
}

/// `dflash2_propose_sampled`'s wire: (path, q_chosen, candidate ids, q_rows).
pub(crate) type Dflash2SampledProposal = (Vec<u32>, Vec<f32>, Vec<u32>, Vec<f32>);

/// Per-round proposal record for the sampled dspark round — everything the rejection
/// walk needs to evaluate the TRUE per-slot proposal distribution q.
pub(crate) enum DsparkDraftSample {
    /// q lives in the round's draft-logits buffer `dl` (markov-biased in place when the
    /// head is armed); per-slot FILTERED stats retained device-contiguous for the accept
    /// gather + host-mirrored for the reject-slot residual.
    Rows {
        th: CudaSlice<f32>,          // [nd] filter thresholds (e-units), slot-indexed
        z: CudaSlice<f32>,           // [nd] renorm masses
        stats: Vec<(f32, f32, f32)>, // host (mx, th, z) per slot
    },
    /// DFlash2 candidate-path selector: q is the recorded candidate-set distribution.
    Selector {
        cand: Vec<u32>,     // [nd*top_k] candidate ids
        q_rows: Vec<f32>,   // [nd*top_k] per-slot candidate probs
        q_chosen: Vec<f32>, // [nd] prob of the drawn candidate (accept-test q)
        top_k: usize,
    },
}

/// The sampled round's verify+accept: filtered p gathered from the trunk's verify logits
/// (row j arbitrates draft `cand[j+1]` — the position mapping the greedy prefix walk uses),
/// the rejection walk over host uniforms, then `next` = bonus (full accept: filtered-Gumbel
/// from the LAST verify row with its OWN fresh stats — the sampfix-20260805 law: that row is
/// one past the gathered set) or the residual sample at the reject slot (family-keyed q:
/// full-row logits for Rows, sparse candidate-set probs for Selector). Returns (m, next) —
/// the exact (accepted-drafts, next-anchor) contract of the greedy `dspark_accept_prefix` +
/// `vam[m]` pair, so both round bodies commit identically downstream.
///
/// PENALIZED SAMPLED (lane/dspark-penalized-sampled-20260821): when the request carries
/// non-identity penalties, the vt verify columns are materialized ONCE into a penalized
/// copy where row j's Keskar pass runs over `pen_win ++ cand[1..=j]` (window-capped) —
/// the tokens committed before position j ON EVERY PATH WHERE ROW j IS CONSULTED,
/// same-round accepts included (row j is only read when drafts 1..j were all accepted,
/// i.e. exactly when `cand[1..=j]` is the committed prefix; the bonus row vt-1 is only
/// read on full accept, when all nq drafts are committed). Every p read — the batched
/// stats+gather, the bonus draw, the reject-slot residual column — points at that buffer,
/// so p is the true penalized per-state target and the committed stream equals plain
/// penalized sampling (the composition gate's penalty fixtures, self-hit included).
/// q stays the RECORDED proposal the drafts were actually drawn from (unpenalized):
/// rejection sampling is unbiased for ANY proposal with `u·q(x) < p(x)` + residual
/// `norm(max(0, p−q))`; penalizing q would only buy acceptance overlap and would cost an
/// evolving-history pass inside the sync-free device chain. `pen_win` is the caller's
/// session window ALREADY trimmed to `min(penalty_last_n, PEN_WINDOW_MAX)` (empty when
/// penalties are off — the unpenalized path is byte-untouched).
/// The verify rows with the request's penalties applied incrementally: row j is penalised
/// over `pen_win ++ cand[1..=j]` (window-capped), i.e. by every token committed before it
/// INCLUDING the same round's drafts, which is exactly the history the plain sampler would
/// hold at that position. One D2D copy, one launch; `tlogits` stays raw.
#[allow(clippy::too_many_arguments)]
pub(crate) fn penalized_verify_rows(
    e: &Engine,
    tlogits: &CudaSlice<f32>,
    cand: &[u32],
    vt: usize,
    n_vocab: usize,
    sp: &crate::spec::SpecSampling,
    pen_win: &[u32],
) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
    let nq = vt - 1;
    let win = sp.penalty_last_n.min(crate::spec::PEN_WINDOW_MAX);
    debug_assert!(pen_win.len() <= win, "pen_win must arrive pre-trimmed");
    let mut hist: Vec<u32> = Vec::with_capacity(pen_win.len() + nq);
    hist.extend_from_slice(pen_win);
    hist.extend_from_slice(&cand[1..=nq]); // drafted tokens: row j reads the first j
    let hd = e.htod_u32_v(&hist)?;
    let mut buf = e.clone_dtod(tlogits)?;
    e.penalize_logits_rows_inc(
        &mut buf,
        &hd,
        pen_win.len(),
        sp.penalty_repeat,
        sp.penalty_freq,
        sp.penalty_present,
        n_vocab,
        vt,
        win,
    )?;
    Ok(buf)
}

/// GREEDY + PENALTIES accept (lane/dspark-greedy-penalised, 2026-09-07): the penalised
/// verify rows, then the plain argmax-prefix walk over them. Row j's argmax is the token the
/// plain host sampler would emit at that position given the same committed history, so the
/// accepted prefix and the correction token are byte-equal to the plain path; the drafts
/// only decide how many rows are kept. Returns `(m, next)` like the sampled accept.
pub(crate) fn dspark_accept_greedy_penalized(
    e: &Engine,
    tlogits: &CudaSlice<f32>,
    cand: &[u32],
    vt: usize,
    n_vocab: usize,
    sp: &crate::spec::SpecSampling,
    pen_win: &[u32],
) -> Result<(usize, u32), Box<dyn std::error::Error>> {
    debug_assert!(sp.greedy_penalized(), "greedy-penalised accept only");
    let ptl = penalized_verify_rows(e, tlogits, cand, vt, n_vocab, sp, pen_win)?;
    let mut am_d = e.stream().alloc_zeros::<u32>(vt)?;
    for r in 0..vt {
        e.argmax_token_device_col(&ptl, r, n_vocab, &mut am_d, r)?;
    }
    let vam = e.dtoh_u32(&am_d)?;
    let m = dspark_accept_prefix(cand, &vam, vt);
    crate::check_tokens(&vam[..=m], n_vocab)?;
    Ok((m, vam[m]))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dspark_accept_sampled(
    e: &Engine,
    tlogits: &CudaSlice<f32>,
    cand: &[u32],
    vt: usize,
    n_vocab: usize,
    dl: &CudaSlice<f32>,
    prop: &DsparkDraftSample,
    sp: &crate::spec::SpecSampling,
    pen_win: &[u32],
    sctr: &mut u32,
    uctr: &mut u32,
) -> Result<(usize, u32), Box<dyn std::error::Error>> {
    let nq = vt - 1; // drafts under this round's verify window
    debug_assert!(nq >= 1 && cand.len() > nq, "sampled accept shape");
    // --- penalized verify columns (identity penalties: no copy, no launch, raw tlogits) ---
    let ptl: Option<CudaSlice<f32>> = if sp.pen_on() {
        Some(penalized_verify_rows(
            e, tlogits, cand, vt, n_vocab, sp, pen_win,
        )?)
    } else {
        None
    };
    let p_src: &CudaSlice<f32> = ptl.as_ref().unwrap_or(tlogits);
    // --- filtered p at the drafted tokens (one batched stats + gather over rows 0..nq-1) ---
    let rows: Vec<i32> = (0..nq as i32).collect();
    let ids: Vec<u32> = cand[1..=nq].to_vec();
    let rowsd = e.htod_i32(&rows)?;
    let idsd = e.htod_u32_v(&ids)?;
    let (mut pth, mut pz, mut pmx) = (e.zeros(nq)?, e.zeros(nq)?, e.zeros(nq)?);
    e.filter_stats(
        p_src, n_vocab, &rowsd, &mut pth, &mut pz, &mut pmx, n_vocab, nq, sp.temp, sp.top_k,
        sp.top_p, sp.min_p,
    )?;
    let mut pj_d = e.zeros(nq)?;
    e.softmax_gather_filtered(
        p_src, n_vocab, &idsd, &rowsd, &pth, &pz, &mut pj_d, n_vocab, nq, sp.temp,
    )?;
    let pj = e.dtoh(&pj_d)?;
    let (pthv, pzv, pmxv) = (e.dtoh(&pth)?, e.dtoh(&pz)?, e.dtoh(&pmx)?);
    // --- q at the drafted tokens (the recorded proposal distribution) ---
    let qj: Vec<f32> = match prop {
        DsparkDraftSample::Rows { th, z, .. } => {
            // dl row j is draft j's (bias-corrected) logits row; th/z are slot-indexed, and
            // rows 0..nq-1 index both the buffer rows and the stat pairs.
            let mut qd = e.zeros(nq)?;
            e.softmax_gather_filtered(
                dl, n_vocab, &idsd, &rowsd, th, z, &mut qd, n_vocab, nq, sp.temp,
            )?;
            e.dtoh(&qd)?
        }
        DsparkDraftSample::Selector { q_chosen, .. } => q_chosen[..nq].to_vec(),
    };
    // --- the rejection walk ---
    let mut us = Vec::with_capacity(nq);
    for _ in 0..nq {
        us.push(crate::spec::host_u01(sp.seed, *uctr));
        *uctr = uctr.wrapping_add(1);
    }
    let m = rejection_accept_len(&pj[..nq], &qj[..nq], &us);
    // --- next anchor: bonus or residual ---
    let next = if m == nq {
        // FULL ACCEPT: bonus ~ filtered p at verify row vt-1 — fresh stats for THIS row.
        // Under penalties p_src row vt-1 carries the FULL drafted block in its window
        // (all nq drafts are committed on this path — the "drafted token penalizes its
        // own successor" case the composition gate's self-hit fixture pins).
        let rows_l = e.htod_i32(&[(vt - 1) as i32])?;
        let (mut th1, mut z1, mut mx1) = (e.zeros(1)?, e.zeros(1)?, e.zeros(1)?);
        e.filter_stats(
            p_src, n_vocab, &rows_l, &mut th1, &mut z1, &mut mx1, n_vocab, 1, sp.temp, sp.top_k,
            sp.top_p, sp.min_p,
        )?;
        let mut pb = e.zeros(n_vocab)?;
        e.gumbel_perturb_filtered_col(
            p_src,
            vt - 1,
            &mut pb,
            n_vocab,
            sp.seed,
            *sctr,
            sp.temp,
            &mx1,
            &th1,
            0,
        )?;
        *sctr = sctr.wrapping_add(1);
        let td = e.argmax_token_device(&pb, n_vocab)?;
        crate::check_token(e.dtoh_u32_one(&td)?, n_vocab)?
    } else {
        // REJECT at slot m: token ~ norm(max(0, p_m - q_m)); p row m's stats come from the
        // gathered set (rows 0..nq-1 cover every reject slot). Under penalties the column
        // copy MUST come from p_src (the penalized buffer) — a raw-tlogits residual is the
        // composition gate's "residual reads unpenalized p" tooth.
        let mut col = e.zeros(n_vocab)?;
        e.copy_view_into(
            &mut col,
            0,
            &p_src.slice(m * n_vocab..(m + 1) * n_vocab),
            n_vocab,
        )?;
        let p_stats = (pmxv[m], pthv[m], pzv[m]);
        let mut tok_d = e.alloc_u32_zeroed(1)?;
        let sc = *sctr;
        *sctr = sctr.wrapping_add(1);
        match prop {
            DsparkDraftSample::Rows { stats, .. } => {
                let mut qbuf = e.zeros(n_vocab)?;
                e.copy_view_into(
                    &mut qbuf,
                    0,
                    &dl.slice(m * n_vocab..(m + 1) * n_vocab),
                    n_vocab,
                )?;
                e.residual_sample_filtered(
                    &col,
                    Some(&qbuf),
                    n_vocab,
                    sp.temp,
                    sp.seed,
                    sc,
                    p_stats,
                    stats[m],
                    &mut tok_d,
                )?;
            }
            DsparkDraftSample::Selector {
                cand: cids,
                q_rows,
                top_k,
                ..
            } => {
                let k = *top_k;
                let ids_m = e.htod_u32_v(&cids[m * k..(m + 1) * k])?;
                let qs_m = e.htod(&q_rows[m * k..(m + 1) * k])?;
                e.residual_sample_sparse_q(
                    &col, &ids_m, &qs_m, k, n_vocab, sp.temp, sp.seed, sc, p_stats, &mut tok_d,
                )?;
            }
        }
        // the residual's fallback gives TOKEN_NONE for a row with no finite value
        crate::check_token(e.dtoh_u32(&tok_d)?[0], n_vocab)?
    };
    Ok((m, next))
}

/// The DFlash2 round attention over the non-causal symmetric window: one seam for both the
/// first-light (`forward_block`) and cached (`forward_round`) arms, dispatching the clipped
/// kernel unless the rollback door is thrown.
///
/// `floor` (lane/spec-exclusions-20260902): the KV's first EXISTING ctx row
/// (`DflashKv::floor`, 0 on every cold-primed or full-tail KV). A COLD-DRAFTER session
/// (`DflashKv::new_cold_at`) or a short-tail import owns rows only from `floor` up; the
/// clipped kernel raises its window floor to it and the drafter attends a shorter context,
/// exactly the program a shorter prompt runs. The legacy full-scan kernel has no floor arm
/// (it would have scored the zero rows below the floor at e^0 each and diluted the real
/// context), which is why the clipped kernel is the only round attention.
#[allow(clippy::too_many_arguments)]
fn d2_windowed_attn(
    e: &Engine,
    q: &CudaSlice<f32>,
    k: &CudaSlice<f32>,
    v: &CudaSlice<f32>,
    attn: &mut CudaSlice<f32>,
    hd: usize,
    nh: usize,
    nkv: usize,
    t: usize,
    t_kv: usize,
    scale: f32,
    c: &DflashCfg,
    floor: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    e.sdpa_naive_w_lo(
        q,
        k,
        v,
        attn,
        hd,
        nh,
        nkv,
        t,
        t_kv,
        scale,
        false,
        c.sliding_window,
        floor,
    )
}

fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}

fn validate_dflash_tensor(
    name: &str,
    info: &memra_gguf::safetensors::StInfo,
    expected: &[u64],
) -> Result<(), String> {
    if info.dtype != "BF16" {
        return Err(format!(
            "DFlash tensor {name} has dtype {}, expected BF16",
            info.dtype
        ));
    }
    let found = info.ne();
    if found != expected {
        return Err(format!(
            "DFlash tensor {name} has shape {found:?}, expected {expected:?}"
        ));
    }
    Ok(())
}

fn validate_dflash_attention_geometry(
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
) -> Result<(), String> {
    if n_head == 0 || n_kv == 0 || head_dim == 0 || !n_head.is_multiple_of(n_kv) {
        return Err(format!(
            "DFlash attention geometry requires nonzero n_head divisible by n_kv; got n_head={n_head}, n_kv={n_kv}, head_dim={head_dim}"
        ));
    }
    n_head
        .checked_mul(head_dim)
        .ok_or("DFlash query-head geometry overflow")?;
    n_kv.checked_mul(head_dim)
        .ok_or("DFlash key/value-head geometry overflow")?;
    Ok(())
}

fn validate_selector_top_k(top_k: usize, vocab: usize) -> Result<(), String> {
    if top_k == 0 || top_k > vocab {
        return Err(format!(
            "DFlash2 selector_top_k {top_k} is outside codebook vocabulary 1..={vocab}"
        ));
    }
    Ok(())
}

fn validate_layer_layout(layer_sliding: &[bool], n_layer: usize) -> Result<(), String> {
    if layer_sliding.len() != n_layer {
        return Err(format!(
            "DFlash layer_types has {} entries, expected num_hidden_layers {n_layer}",
            layer_sliding.len()
        ));
    }
    Ok(())
}

/// Host q8_0 encode (ggml block layout: [d f16][32 x i8] = 34B/32 vals). The drafter's
/// weights ride the dp4a fast path at 1.6GB resident (bf16 3.1GB + the 31B trunk OOM'd
/// 24GB; f32 6.2GB worse). Drafter quantization moves ACCEPTANCE only — verify exactness
/// is structural.
fn encode_q8_0(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() / 32 * 34);
    for blk in vals.chunks_exact(32) {
        let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let dh = half_from_f32(d);
        out.extend_from_slice(&dh.to_le_bytes());
        for &v in blk {
            out.push(((v * id).round().clamp(-127.0, 127.0)) as i8 as u8);
        }
    }
    out
}

/// Host q4_0 encode (ggml: [d f16][16B packed nibbles] = 18B/32 vals; q = round(v/d)+8,
/// d = amax/-7 sign trick NOT used — plain amax/7? ggml uses d = max/-8 .. follow ggml:
/// d = amax / -8 when the max is negative-dominant; reference quantize_row_q4_0: d =
/// max(|v|)/-8 signed-max form). Implemented to match ggml quantize_row_q4_0_ref.
fn encode_q4_0(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() / 32 * 18);
    for blk in vals.chunks_exact(32) {
        // ggml ref: pick the value with the LARGEST |v| (keeping sign), d = that / -8
        let mut amax = 0f32;
        let mut mx = 0f32;
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                mx = v;
            }
        }
        let d = mx / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half_from_f32(d).to_le_bytes());
        for j in 0..16 {
            let x0 = (blk[j] * id + 8.5).clamp(0.0, 15.0) as u8;
            let x1 = (blk[j + 16] * id + 8.5).clamp(0.0, 15.0) as u8;
            out.push(x0 | (x1 << 4));
        }
    }
    out
}

fn half_from_f32(v: f32) -> u16 {
    // f32 -> IEEE f16 (round-to-nearest-even; range of q8_0 d values is tame)
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7fffff;
    if exp <= 0 {
        return sign;
    } // flush tiny d to zero
    if exp >= 31 {
        return sign | 0x7c00;
    } // inf (unreachable for sane d)
    let mut h = sign | ((exp as u16) << 10) | ((man >> 13) as u16);
    // round to nearest even on the truncated 13 bits
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    h
}

impl DflashDraft {
    /// Load the backbone-only checkpoint dir (config.json + model.safetensors, bf16).
    /// Config scalars ride a minimal extractor (no json dep in-tree — HfConfig precedent).
    pub fn load(e: &Engine, dir: &std::path::Path) -> Result<Self, Box<dyn std::error::Error>> {
        trace_allocation_phase(e, "draft-weights-before")?;
        let txt = std::fs::read_to_string(dir.join("config.json"))?;
        fn num(txt: &str, key: &str) -> Option<f64> {
            let i = txt.find(&format!("\"{key}\""))?;
            let rest = &txt[i..];
            let colon = rest.find(':')?;
            let val: String = rest[colon + 1..]
                .trim_start()
                .chars()
                .take_while(|c| {
                    c.is_ascii_digit()
                        || *c == '.'
                        || *c == '-'
                        || *c == 'e'
                        || *c == 'E'
                        || *c == '+'
                })
                .collect();
            val.parse().ok()
        }
        fn num_list(txt: &str, key: &str) -> Vec<usize> {
            let Some(i) = txt.find(&format!("\"{key}\"")) else {
                return Vec::new();
            };
            let rest = &txt[i..];
            let (Some(a), Some(b)) = (rest.find('['), rest.find(']')) else {
                return Vec::new();
            };
            rest[a + 1..b]
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect()
        }
        /// Substring of the JSON OBJECT value of a top-level key (brace-balanced) —
        /// the explicit scoped parse the DFlash2 census demands: `dflash_config` and
        /// `rope_parameters` are nested objects, and finding their keys by global
        /// `txt.find` is luck, not a contract (DFLASH2-EVAL-20260820.md §5.1).
        fn scope<'a>(txt: &'a str, key: &str) -> Option<&'a str> {
            let i = txt.find(&format!("\"{key}\""))?;
            let rest = &txt[i..];
            let open = rest.find('{')?;
            let mut depth = 0usize;
            for (j, ch) in rest[open..].char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(&rest[open..open + j + 1]);
                        }
                    }
                    _ => {}
                }
            }
            None
        }
        // Family detection is the ARCHITECTURES string, not tensor presence: a DFlash2
        // checkpoint whose new tensors were stripped must REFUSE, not degrade into the
        // 58-tensor untrained program (DFLASH2-EVAL-20260820.md §3).
        let is_dflash2 = {
            let arch = scope_list(&txt, "architectures");
            arch.contains("DFlash2DraftModel")
        };
        fn scope_list(txt: &str, key: &str) -> String {
            let Some(i) = txt.find(&format!("\"{key}\"")) else {
                return String::new();
            };
            let rest = &txt[i..];
            match (rest.find('['), rest.find(']')) {
                (Some(a), Some(b)) if a < b => rest[a + 1..b].to_string(),
                _ => String::new(),
            }
        }
        // DFlash2 scalars parse from their OWN scopes; other families keep the
        // historical global-find behavior byte-identically.
        let d2_cfg_txt: Option<&str> = if is_dflash2 {
            Some(
                scope(&txt, "dflash_config")
                    .ok_or("DFlash2DraftModel config.json has no dflash_config object")?,
            )
        } else {
            None
        };
        let required_usize =
            |scope: &str, k: &str, label: &str| -> Result<usize, Box<dyn std::error::Error>> {
                let value = num(scope, k).ok_or_else(|| format!("{label} missing {k}"))?;
                if !value.is_finite()
                    || value < 0.0
                    || value.fract() != 0.0
                    || value > usize::MAX as f64
                {
                    return Err(format!("{label} {k}={value} is not a non-negative usize").into());
                }
                Ok(value as usize)
            };
        let g = |k: &str| required_usize(&txt, k, "config");
        let g2 = |k: &str| {
            required_usize(
                d2_cfg_txt.ok_or("DFlash2 config scope is unavailable")?,
                k,
                "dflash_config",
            )
        };
        // layer_types order: count entries, mark sliding ones
        let layer_sliding: Vec<bool> = {
            let i = txt
                .find("\"layer_types\"")
                .ok_or("config missing layer_types")?;
            let rest = &txt[i..];
            let a = rest.find('[').ok_or("layer_types is not an array")?;
            let b = rest.find(']').ok_or("layer_types array is unterminated")?;
            rest[a + 1..b]
                .split(',')
                .map(|s| s.contains("sliding_attention"))
                .collect()
        };
        // sliding_window is null on all-full-attention exports (q38 arm-a); the window
        // only constrains rounds when a sliding layer exists (reference: resolve_dflash_
        // attention_layout returns None when no layer slides).
        let sliding_window = if layer_sliding.iter().any(|&s| s) {
            g("sliding_window")?
        } else {
            num(&txt, "sliding_window")
                .map(|v| v as usize)
                .unwrap_or(usize::MAX)
        };
        // Explicit top-level is_causal (z-lab reference: overrides the layer-type
        // default). Parsed as a bare bool; absent = None (historical arms unchanged).
        let is_causal = txt
            .find("\"is_causal\"")
            .and_then(|i| txt[i..].find(':').map(|c| i + c + 1))
            .map(|v| txt[v..].trim_start().starts_with("true"));
        let cfg = DflashCfg {
            hidden: g("hidden_size")?,
            n_head: g("num_attention_heads")?,
            n_kv: g("num_key_value_heads")?,
            head_dim: g("head_dim")?,
            n_ff: g("intermediate_size")?,
            n_layer: g("num_hidden_layers")?,
            eps: num(&txt, "rms_norm_eps").ok_or("config missing rms_norm_eps")? as f32,
            // DFlash2 (transformers-5 style): rope_theta lives in the nested
            // rope_parameters object — parse it from its scope, not by global find.
            rope_theta: if is_dflash2 {
                let rp = scope(&txt, "rope_parameters")
                    .ok_or("DFlash2 config has no rope_parameters")?;
                if !rp.contains("\"default\"") {
                    return Err(format!(
                        "DFlash2 rope_parameters rope_type is not default; refusing {rp}"
                    )
                    .into());
                }
                num(rp, "rope_theta").ok_or("rope_parameters missing rope_theta")? as f32
            } else {
                num(&txt, "rope_theta").ok_or("config missing rope_theta")? as f32
            },
            block_size: if is_dflash2 {
                g2("block_size")?
            } else {
                g("block_size")?
            },
            mask_token_id: u32::try_from(if is_dflash2 {
                g2("mask_token_id")?
            } else {
                g("mask_token_id")?
            })
            .map_err(|_| "DFlash mask_token_id does not fit u32")?,
            target_layer_ids: if is_dflash2 {
                num_list(
                    d2_cfg_txt.ok_or("DFlash2 config scope is unavailable")?,
                    "target_layer_ids",
                )
            } else {
                num_list(&txt, "target_layer_ids")
            },
            sliding_window,
            layer_sliding,
            strategy_dspark: dspark_strategy_census(&txt),
            is_causal,
        };
        if cfg.n_layer == 0 || cfg.n_layer > 1_024 {
            return Err(format!(
                "DFlash num_hidden_layers {} is outside 1..=1024",
                cfg.n_layer
            )
            .into());
        }
        if cfg.hidden == 0
            || cfg.n_head == 0
            || cfg.n_kv == 0
            || cfg.head_dim == 0
            || cfg.n_ff == 0
            || !cfg.eps.is_finite()
            || cfg.eps <= 0.0
            || !cfg.rope_theta.is_finite()
            || cfg.rope_theta <= 0.0
        {
            return Err("DFlash config carries zero or non-finite model geometry".into());
        }
        validate_dflash_attention_geometry(cfg.n_head, cfg.n_kv, cfg.head_dim)?;
        validate_layer_layout(&cfg.layer_sliding, cfg.n_layer)?;
        if is_dflash2 {
            // The windowed round arm implements the reference's NON-causal symmetric
            // window only (config `is_causal: false` on the q38 DFlash2 export). A
            // causal DFlash2 variant is a different mask program — refuse it rather
            // than run the wrong one fluently.
            if cfg.is_causal != Some(false) {
                return Err(format!(
                    "DFlash2 requires explicit is_causal=false; got {:?}",
                    cfg.is_causal
                )
                .into());
            }
            if !cfg.layer_sliding.iter().all(|&sliding| sliding) {
                return Err(format!(
                    "DFlash2 expects all layers sliding_attention; got {:?}",
                    cfg.layer_sliding
                )
                .into());
            }
            if cfg.block_size > cfg.sliding_window {
                return Err(format!(
                    "DFlash2 block {} exceeds sliding window {}",
                    cfg.block_size, cfg.sliding_window
                )
                .into());
            }
        }
        let st = memra_gguf::safetensors::StModel::open(&dir.join("model.safetensors"))?;
        let validate = |name: &str,
                        info: &memra_gguf::safetensors::StInfo,
                        expected: &[u64]|
         -> Result<(), Box<dyn std::error::Error>> {
            validate_dflash_tensor(name, info, expected).map_err(Into::into)
        };
        // 1D norm weights ride raw slices; 2D matmul weights ride GpuTensor::Float
        // (cuBLASLt f32 arm — the Stage-A numeric class, right for oracle parity).
        let up =
            |name: &str, expected: &[u64]| -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
                let (info, bytes) = st
                    .raw(name)
                    .ok_or_else(|| format!("missing tensor {name}"))?;
                validate(name, info, expected)?;
                e.htod(&bf16_to_f32(bytes))
            };
        // Precision policy (MEMRA_DFLASH_PREC seam): "q4" = all q4_0 (DEFAULT since
        // lane/dflash2-head-trim 2026-08-25, owner-ratified): measured on BOTH engaging
        // card classes at unchanged acceptance — RTX PRO 6000 dspark_q38_gate x3
        // interleaved 157.9 vs q8 152.4 spec tok/s (accept 0.662 vs 0.656, ALL EXACT;
        // darklanes research/dflash2-pro6000-20260824/prec-ladder + trim cells) and the
        // 5090 rig cell that shipped the arm (PR #41). "q8" = all q8_0 (1.6GB, the
        // pre-flip default = the rollback seam); "mixed" = bf16 attn+fc (the
        // ctx-conditioning path) + q8_0 ffn (~2.2GB — fits the ~2.8GB headroom beside
        // the 31B trunk); "bf16" = all bf16 (parity runs, no target). The asymmetric
        // "q5" arm was measured DEFECTIVE (acceptance 0.656 -> 0.424) and never landed.
        let prec_env = std::env::var("MEMRA_DFLASH_PREC").ok();
        let prec = dflash_precision(prec_env.as_deref())?;
        let upw = |name: &str, expected: &[u64]| -> Result<GpuTensor, Box<dyn std::error::Error>> {
            let (info, bytes) = st
                .raw(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            validate(name, info, expected)?;
            let shape = info.ne(); // ggml order: ne[0]=in_f, ne[1]=out_f
            let in_f = shape[0] as usize;
            let is_ffn = name.contains(".mlp.");
            let bf16 = prec == "bf16"
                || (prec == "mixed" && !is_ffn)
                || (prec == "fc" && name == "fc.weight");
            if bf16 {
                return Ok(GpuTensor::FloatBf16 {
                    data: e.upload_u8(bytes)?,
                    ne: shape.to_vec(),
                });
            }
            let f32s = bf16_to_f32(bytes);
            if prec == "q4" {
                let q = encode_q4_0(&f32s);
                return Ok(GpuTensor::Quant {
                    bytes: e.upload_u8(&q)?,
                    qtype: crate::QT_Q4_0,
                    row_bytes: in_f / 32 * 18,
                    ne: shape.to_vec(),
                    scale: 1.0,
                    rp: false,
                    #[cfg(memra_cutlass)]
                    cutlass: None,
                    fp8: None,
                    blk: None,
                    rp4: None,
                    f16: None,
                    a4: None,
                });
            }
            let q = encode_q8_0(&f32s);
            Ok(GpuTensor::Quant {
                bytes: e.upload_u8(&q)?,
                qtype: crate::QT_Q8_0,
                row_bytes: in_f / 32 * 34,
                ne: shape.to_vec(),
                scale: 1.0,
                rp: false,
                #[cfg(memra_cutlass)]
                cutlass: None,
                fp8: None,
                blk: None,
                rp4: None,
                f16: None,
                a4: None,
            })
        };
        let hidden = cfg.hidden as u64;
        let q_width = cfg
            .n_head
            .checked_mul(cfg.head_dim)
            .ok_or("DFlash q geometry overflow")? as u64;
        let kv_width = cfg
            .n_kv
            .checked_mul(cfg.head_dim)
            .ok_or("DFlash kv geometry overflow")? as u64;
        let ff = cfg.n_ff as u64;
        let head_dim = cfg.head_dim as u64;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("layers.{i}.{s}");
            layers.push(DflashLayer {
                wq: upw(&p("self_attn.q_proj.weight"), &[hidden, q_width])?,
                wk: upw(&p("self_attn.k_proj.weight"), &[hidden, kv_width])?,
                wv: upw(&p("self_attn.v_proj.weight"), &[hidden, kv_width])?,
                wo: upw(&p("self_attn.o_proj.weight"), &[q_width, hidden])?,
                w_gate: upw(&p("mlp.gate_proj.weight"), &[hidden, ff])?,
                w_up: upw(&p("mlp.up_proj.weight"), &[hidden, ff])?,
                w_down: upw(&p("mlp.down_proj.weight"), &[ff, hidden])?,
                ln_in: up(&p("input_layernorm.weight"), &[hidden])?,
                ln_post: up(&p("post_attention_layernorm.weight"), &[hidden])?,
                q_norm: up(&p("self_attn.q_norm.weight"), &[head_dim])?,
                k_norm: up(&p("self_attn.k_norm.weight"), &[head_dim])?,
            });
        }
        let markov = if let Some((info, bytes)) = st.raw("markov_head.markov_w1.weight") {
            let sh = info.ne(); // [rank, vocab] in ggml order (safetensors [V, rank] reversed)
            if info.dtype != "BF16" || sh.len() != 2 {
                return Err("markov_head.markov_w1.weight must be rank-2 BF16".into());
            }
            let (rank, vocab) = (sh[0] as usize, sh[1] as usize);
            let (i2, b2) = st
                .raw("markov_head.markov_w2.weight")
                .ok_or("markov_w2 missing beside markov_w1")?;
            validate("markov_head.markov_w2.weight", i2, &sh)?;
            // w2 follows the precision seam: bf16 for parity runs (the q8_0 encode is a
            // serving-size choice and would put quant error inside the markov-logits gate),
            // q8_0 otherwise (acceptance-only impact, like the trunk weights).
            let w2 = if prec == "bf16" {
                GpuTensor::FloatBf16 {
                    data: e.upload_u8(b2)?,
                    ne: i2.ne().to_vec(),
                }
            } else {
                let w2f = bf16_to_f32(b2);
                let w2q = encode_q8_0(&w2f);
                GpuTensor::Quant {
                    bytes: e.upload_u8(&w2q)?,
                    qtype: crate::QT_Q8_0,
                    row_bytes: rank / 32 * 34,
                    ne: vec![rank as u64, vocab as u64],
                    scale: 1.0,
                    rp: false,
                    #[cfg(memra_cutlass)]
                    cutlass: None,
                    fp8: None,
                    blk: None,
                    rp4: None,
                    f16: None,
                    a4: None,
                }
            };
            Some(MarkovHead {
                w1_bf16: e.upload_u8(bytes)?,
                w2,
                rank,
                vocab,
            })
        } else {
            None
        };
        let confidence = if let Some((info, bytes)) = st.raw("confidence_head.proj.weight") {
            let sh = info.ne(); // ggml order: ne[0]=in_dim, ne[1]=1
            if info.dtype != "BF16" || sh.len() != 2 || sh[1] != 1 {
                return Err("confidence_head.proj.weight must be BF16 [in_dim, 1]".into());
            }
            let in_dim = sh[0] as usize;
            let (bi, bb) = st
                .raw("confidence_head.proj.bias")
                .ok_or("confidence bias missing beside weight")?;
            validate("confidence_head.proj.bias", bi, &[1])?;
            let with_markov = markov
                .as_ref()
                .map(|m| in_dim == cfg.hidden + m.rank)
                .unwrap_or(false);
            if !with_markov && in_dim != cfg.hidden {
                return Err(format!(
                    "confidence_head in_dim {in_dim} matches neither hidden {} nor hidden+rank",
                    cfg.hidden
                )
                .into());
            }
            Some(ConfidenceHead {
                w: bf16_to_f32(bytes),
                b: bf16_to_f32(bb)[0],
                in_dim,
                with_markov,
            })
        } else {
            None
        };
        // ---- DFlash2 family tensors (DFLASH2-EVAL-20260820.md §2): 10 conv modules
        // (base_kernel + kernel_projection around attention AND mlp in EVERY layer) +
        // the candidate path selector (hidden_projection + two codebooks). REQUIRED
        // when the arch says DFlash2DraftModel: a missing tensor is a refusal (`?`),
        // never a degraded program.
        let dflash2 = if is_dflash2 {
            if markov.is_some() || confidence.is_some() {
                return Err(
                    "DFlash2 checkpoint carries unsupported markov/confidence tensors".into(),
                );
            }
            let rank = g2("selector_rank")?;
            let top_k = g2("selector_top_k")?;
            let conv_k = g2("conv_kernel_size")?;
            let group_size = g2("conv_group_size")?;
            if rank == 0
                || top_k == 0
                || conv_k == 0
                || group_size == 0
                || !cfg.hidden.is_multiple_of(group_size)
            {
                return Err(
                    "DFlash2 selector/convolution geometry is zero or not divisible".into(),
                );
            }
            let groups = cfg.hidden / group_size;
            let load_conv = |name: &str| -> Result<Dflash2Conv, Box<dyn std::error::Error>> {
                let (bi, bb) = st
                    .raw(&format!("{name}.base_kernel"))
                    .ok_or_else(|| format!("DFlash2 census: missing {name}.base_kernel"))?;
                // safetensors [2, k, hidden] -> ggml ne reversed [hidden, k, 2]
                validate(
                    &format!("{name}.base_kernel"),
                    bi,
                    &[cfg.hidden as u64, conv_k as u64, 2],
                )?;
                let pname = format!("{name}.kernel_projection.weight");
                let (pi, _pb) = st
                    .raw(&pname)
                    .ok_or_else(|| format!("DFlash2 census: missing {pname}"))?;
                let projected = 2usize
                    .checked_mul(conv_k)
                    .and_then(|value| value.checked_mul(groups))
                    .ok_or("DFlash2 convolution projection geometry overflow")?;
                let expected = [cfg.hidden as u64, projected as u64];
                validate(&pname, pi, &expected)?;
                Ok(Dflash2Conv {
                    base: e.htod(&bf16_to_f32(bb))?,
                    proj: upw(&pname, &expected)?,
                })
            };
            let mut attn_conv = Vec::with_capacity(cfg.n_layer);
            let mut mlp_conv = Vec::with_capacity(cfg.n_layer);
            for i in 0..cfg.n_layer {
                attn_conv.push(load_conv(&format!("layers.{i}.attention_conv"))?);
                mlp_conv.push(load_conv(&format!("layers.{i}.mlp_conv"))?);
            }
            // Codebooks: stored WITHOUT `.weight` (checkpoint quirk; reference
            // from_pretrained maps the keys). Host-resident raw bf16.
            let cb = |name: &str| -> Result<(Vec<u8>, usize), Box<dyn std::error::Error>> {
                let (ci, cbytes) = st
                    .raw(&format!("candidate_selector.{name}"))
                    .ok_or_else(|| format!("DFlash2 census: missing candidate_selector.{name}"))?;
                let ne = ci.ne(); // ggml: [rank, V]
                if ci.dtype != "BF16" || ne.len() != 2 || ne[0] as usize != rank {
                    return Err(format!(
                        "candidate_selector.{name} must be rank-2 BF16 with inner rank {rank}; found {:?} {}",
                        ne, ci.dtype
                    )
                    .into());
                }
                Ok((cbytes.to_vec(), ne[1] as usize))
            };
            let (pred_codebook, v1) = cb("predecessor_codebook")?;
            let (succ_codebook, v2) = cb("successor_codebook")?;
            if v1 != v2 {
                return Err(format!("DFlash2 codebook vocab mismatch: {v1} != {v2}").into());
            }
            validate_selector_top_k(top_k, v1)?;
            let hp_name = "candidate_selector.hidden_projection.weight";
            let (hi, _hb) = st
                .raw(hp_name)
                .ok_or_else(|| format!("DFlash2 census: missing {hp_name}"))?;
            let hp_expected = [cfg.hidden as u64, rank as u64];
            validate(hp_name, hi, &hp_expected)?;
            Some(Dflash2Head {
                attn_conv,
                mlp_conv,
                hidden_proj: upw(hp_name, &hp_expected)?,
                pred_codebook,
                succ_codebook,
                rank,
                top_k,
                conv_k,
                group_size,
                vocab: v1,
            })
        } else {
            None
        };
        // CENSUS GATE: every tensor in the export must be consumed by the map above.
        // DSpark-class checkpoints (markov head present) and DFlash2 checkpoints
        // REFUSE on unrecognized names — an unmapped tensor is a semantic program we
        // would silently drop (house law). Plain dflash checkpoints keep the
        // historical warn-only behavior.
        {
            let mut consumed: std::collections::HashSet<String> = std::collections::HashSet::new();
            for i in 0..cfg.n_layer {
                for s in [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.o_proj.weight",
                    "self_attn.q_norm.weight",
                    "self_attn.k_norm.weight",
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                    "mlp.down_proj.weight",
                ] {
                    consumed.insert(format!("layers.{i}.{s}"));
                }
                if dflash2.is_some() {
                    for s in [
                        "attention_conv.base_kernel",
                        "attention_conv.kernel_projection.weight",
                        "mlp_conv.base_kernel",
                        "mlp_conv.kernel_projection.weight",
                    ] {
                        consumed.insert(format!("layers.{i}.{s}"));
                    }
                }
            }
            for s in [
                "fc.weight",
                "hidden_norm.weight",
                "norm.weight",
                "markov_head.markov_w1.weight",
                "markov_head.markov_w2.weight",
                "confidence_head.proj.weight",
                "confidence_head.proj.bias",
            ] {
                consumed.insert(s.into());
            }
            if dflash2.is_some() {
                for s in [
                    "candidate_selector.hidden_projection.weight",
                    "candidate_selector.predecessor_codebook",
                    "candidate_selector.successor_codebook",
                ] {
                    consumed.insert(s.into());
                }
            }
            let leftovers: Vec<&String> = st.names().filter(|n| !consumed.contains(*n)).collect();
            if !leftovers.is_empty() {
                if markov.is_some() || dflash2.is_some() {
                    return Err(format!(
                        "dspark/dflash2 census: unrecognized tensors {leftovers:?}"
                    )
                    .into());
                }
                eprintln!("[dflash census] unmapped tensors (ignored): {leftovers:?}");
            }
        }
        // YaRN rope from config rope_parameters (HF _compute_yarn_parameters, verified
        // numerically vs Qwen3RotaryEmbedding on the arm-a export).
        let rope_yarn =
            if txt.contains("\"rope_type\": \"yarn\"") || txt.contains("\"rope_type\":\"yarn\"") {
                let factor = num(&txt, "factor").ok_or("yarn missing factor")?;
                let orig = num(&txt, "original_max_position_embeddings")
                    .ok_or("yarn missing original_max_position_embeddings")?;
                let beta_fast = num(&txt, "beta_fast").ok_or("yarn missing beta_fast")?;
                let beta_slow = num(&txt, "beta_slow").ok_or("yarn missing beta_slow")?;
                if !factor.is_finite()
                    || factor <= 0.0
                    || !orig.is_finite()
                    || orig <= 0.0
                    || !beta_fast.is_finite()
                    || !beta_slow.is_finite()
                {
                    return Err("yarn parameters must be finite and positive".into());
                }
                let base = cfg.rope_theta as f64;
                let d = cfg.head_dim as f64;
                let corr =
                    |r: f64| d * (orig / (r * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
                let low = corr(beta_fast).floor().max(0.0);
                let high = corr(beta_slow).ceil().min(d - 1.0);
                let half = cfg.head_dim / 2;
                let mut ff = Vec::with_capacity(half);
                for j in 0..half {
                    let base_inv = base.powf(-2.0 * j as f64 / d);
                    let ramp = (((j as f64) - low) / (high - low)).clamp(0.0, 1.0);
                    let ex = 1.0 - ramp; // extrapolation share
                    let yarn_inv = (base_inv / factor) * (1.0 - ex) + base_inv * ex;
                    ff.push((base_inv / yarn_inv) as f32);
                }
                let mscale = (0.1 * factor.ln() + 1.0) as f32;
                Some((e.htod(&ff)?, mscale))
            } else {
                None
            };
        let fc_in = cfg
            .target_layer_ids
            .len()
            .checked_mul(cfg.hidden)
            .ok_or("DFlash fc geometry overflow")? as u64;
        let fc = upw("fc.weight", &[fc_in, hidden])?;
        // Ratified-default receipts (capacity-keyed-defaults law: the active program is
        // NAMED at load, never inferred from silence). The boot output-sample gate greps
        // these lines; a run whose log lacks them did not load this code.
        eprintln!(
            "[dspark] precision={prec} (MEMRA_DFLASH_PREC {})",
            if prec_env.is_some() { "set" } else { "unset" },
        );
        eprintln!(
            "[dspark] harvest={} (checkpoint census dflash2={} strategy_dspark={}, \
             MEMRA_DSPARK_HARVEST {})",
            DsparkHarvest::for_family_value(
                dflash2.is_some(),
                std::env::var("MEMRA_DSPARK_HARVEST").ok().as_deref(),
                cfg.strategy_dspark,
            )
            .name(),
            dflash2.is_some(),
            cfg.strategy_dspark,
            match std::env::var("MEMRA_DSPARK_HARVEST") {
                Ok(v) if !v.is_empty() => "set",
                _ => "unset",
            },
        );
        eprintln!(
            "[dspark] verify-window={:?} (signal {}, profile {}, MEMRA_DSPARK_VT {})",
            DsparkVtPolicy::resolve_for_profile(
                confidence.is_some(),
                dflash2.is_some(),
                e.hardware_profile().engine.dflash2_verify_window,
            ),
            if confidence.is_some() {
                "accept-rate head"
            } else if dflash2.is_some() {
                "dflash2 selector-q"
            } else {
                "absent -> ladder"
            },
            e.hardware_profile().package.package_name(),
            match std::env::var("MEMRA_DSPARK_VT") {
                Ok(v) if !v.is_empty() => "set",
                _ => "unset",
            },
        );
        let draft = Self {
            fc,
            hidden_norm: up("hidden_norm.weight", &[hidden])?,
            norm: up("norm.weight", &[hidden])?,
            cfg,
            layers,
            markov,
            confidence,
            rope_yarn,
            dflash2,
        };
        trace_allocation_phase(e, "draft-weights-after")?;
        Ok(draft)
    }

    /// Rope q or k rows in place: yarn (ff divisors + post-rope mscale) when the config
    /// carries it, plain neox otherwise. One primitive for all five drafter rope sites.
    fn rope_rows(
        &self,
        e: &Engine,
        x: &mut CudaSlice<f32>,
        pos_d: &CudaSlice<i32>,
        n_heads: usize,
        n_tokens: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let c = &self.cfg;
        match &self.rope_yarn {
            Some((ff, mscale)) => {
                e.rope_neox_ff(
                    x,
                    pos_d,
                    c.head_dim,
                    c.head_dim,
                    n_heads,
                    n_tokens,
                    c.rope_theta,
                    1.0,
                    ff,
                )?;
                e.scale_inplace(x, *mscale, n_tokens * n_heads * c.head_dim)?;
            }
            None => {
                e.rope_neox(
                    x,
                    pos_d,
                    c.head_dim,
                    c.head_dim,
                    n_heads,
                    n_tokens,
                    c.rope_theta,
                    1.0,
                )?;
            }
        }
        Ok(())
    }

    /// f32 GEMM helper via the engine Float arm (cuBLASLt): y[t, out_f].
    fn mm(
        &self,
        e: &Engine,
        w: &GpuTensor,
        x: &CudaSlice<f32>,
        t: usize,
        _in_f: usize,
        _out_f: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        e.matmul(w, x, t)
    }

    /// DFlash2 conv `prepare` (reference GroupedDynamicCausalConv.prepare): projects
    /// the pre-conv rows to BOTH dynamic kernels, convolves the rows with base half 0
    /// + dyn half 0, and returns (convolved rows, the dyn projection) — `finish`
    ///   reuses the SAME projection's half 1. Block-local causal shift (row 0 zero-pads).
    pub fn d2_conv_prepare(
        &self,
        e: &Engine,
        conv: &Dflash2Conv,
        xn: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<(CudaSlice<f32>, CudaSlice<f32>), Box<dyn std::error::Error>> {
        let d2 = self
            .dflash2
            .as_ref()
            .expect("d2_conv on a non-dflash2 draft");
        let h = self.cfg.hidden;
        let groups = h / d2.group_size;
        let dyn_ = self.mm(e, &conv.proj, xn, rows, h, 2 * d2.conv_k * groups)?;
        let mut out = e.uninit(rows * h)?;
        e.dflash2_dynconv(
            xn,
            &dyn_,
            &conv.base,
            &mut out,
            rows,
            h,
            d2.group_size,
            d2.conv_k,
            0,
        )?;
        Ok((out, dyn_))
    }

    /// DFlash2 conv `finish`: convolves the sublayer OUTPUT rows with base half 1 +
    /// dyn half 1 (dyn from the matching `prepare`).
    pub fn d2_conv_finish(
        &self,
        e: &Engine,
        conv: &Dflash2Conv,
        y: &CudaSlice<f32>,
        dyn_: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let d2 = self
            .dflash2
            .as_ref()
            .expect("d2_conv on a non-dflash2 draft");
        let h = self.cfg.hidden;
        let mut out = e.uninit(rows * h)?;
        e.dflash2_dynconv(
            y,
            dyn_,
            &conv.base,
            &mut out,
            rows,
            h,
            d2.group_size,
            d2.conv_k,
            1,
        )?;
        Ok(out)
    }

    /// DFlash2 proposal (reference `DFlash2DraftModel.propose`, greedy arm): device
    /// top-k over the draft logits + the rank-`r` hidden projection, ONE small dtoh
    /// (~nd*(2k+rank) floats — the same per-round sync slot the markov chain's token
    /// readback occupies), then the host codebook walk. Returns the nd drafted tokens
    /// (mask-fill rows 1..b-1; the anchor row is not a draft).
    #[allow(clippy::too_many_arguments)] // allow: the parameter list mirrors the kernel/FFI/call contract; bundling into a struct is a refactor, not a lint fix
    pub fn dflash2_propose_greedy(
        &self,
        e: &Engine,
        dl: &CudaSlice<f32>,
        rows: &CudaSlice<f32>,
        nd: usize,
        n_vocab: usize,
        anchor: u32,
        d2t: Option<&[u32]>,
    ) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        Ok(self
            .dflash2_propose_greedy_q(e, dl, rows, nd, n_vocab, anchor, d2t)?
            .0)
    }

    /// [`Self::dflash2_propose_greedy`] with the walk's per-slot confidence returned
    /// (lane/glm5-loop-port, 2026-08-30): q[p] = the chosen candidate's softmax mass over
    /// its slot's candidate set at T=1 — the statistic the glm5 loop's MEMRA_SPEC_PMIN
    /// tau-slot truncation thresholds on. Same walk, same path, same one-DtoH sync slot.
    #[allow(clippy::too_many_arguments)]
    // allow: mirrors the greedy propose contract it wraps
    pub fn dflash2_propose_greedy_q(
        &self,
        e: &Engine,
        dl: &CudaSlice<f32>,
        rows: &CudaSlice<f32>,
        nd: usize,
        n_vocab: usize,
        anchor: u32,
        d2t: Option<&[u32]>,
    ) -> Result<(Vec<u32>, Vec<f32>), Box<dyn std::error::Error>> {
        let d2 = self
            .dflash2
            .as_ref()
            .expect("dflash2_propose on a non-dflash2 draft");
        if n_vocab > d2.vocab || d2.top_k > n_vocab {
            return Err(format!(
                "DFlash2 proposal geometry invalid: target vocab {n_vocab}, selector vocab {}, top_k {}",
                d2.vocab, d2.top_k
            )
            .into());
        }
        if let Some(map) = d2t
            && map.len() < n_vocab
        {
            return Err(format!(
                "DFlash2 d2t has {} entries, fewer than proposal vocab {n_vocab}",
                map.len()
            )
            .into());
        }
        let (vals_d, idx_d) = e.topk_rows(dl, nd, n_vocab, d2.top_k)?;
        let hproj_d = e.matmul(&d2.hidden_proj, rows, nd)?;
        let unary = e.dtoh(&vals_d)?;
        let mut cand = e.dtoh_u32(&idx_d)?;
        // memra#95: refuse a selector row the top-k could not fill, BEFORE the d2t remap.
        dflash2_guard_candidates(&cand, n_vocab, "dflash2 greedy proposal")?;
        // TRIMMED draft head (lane/dflash2-head-trim, 2026-08-25): `dl` was scored over the
        // FR-Spec-gathered rows, so candidate index i names trimmed row i — remap to the true
        // token id BEFORE the selector walk (the codebooks and the verify block index the full
        // vocabulary). Same permute-the-proposal law as the MTP arm's spec.rs d2t map; verify
        // stays full-vocab, so the trim moves acceptance only, never output.
        if let Some(map) = d2t {
            for c in cand.iter_mut() {
                *c = map[*c as usize];
            }
        }
        let hproj = e.dtoh(&hproj_d)?;
        Ok(d2.walk_greedy_q(&unary, &cand, &hproj, anchor, nd))
    }

    /// DFlash2 proposal, SAMPLED arm (reference `DFlash2DraftModel.propose` at T>0): same
    /// device top-k + hidden projection + one dtoh as the greedy arm, then the host
    /// candidate-set softmax walk (`dflash2_walk_sampled`) drawing one host-Philox uniform
    /// per slot from the session's `uctr` stream. Returns (path, q_chosen, cand, q_rows).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dflash2_propose_sampled(
        &self,
        e: &Engine,
        dl: &CudaSlice<f32>,
        rows: &CudaSlice<f32>,
        nd: usize,
        n_vocab: usize,
        anchor: u32,
        temp: f32,
        seed: u64,
        uctr: &mut u32,
        d2t: Option<&[u32]>,
    ) -> Result<Dflash2SampledProposal, Box<dyn std::error::Error>> {
        let d2 = self
            .dflash2
            .as_ref()
            .expect("dflash2_propose on a non-dflash2 draft");
        if n_vocab > d2.vocab || d2.top_k > n_vocab {
            return Err(format!(
                "DFlash2 proposal geometry invalid: target vocab {n_vocab}, selector vocab {}, top_k {}",
                d2.vocab, d2.top_k
            )
            .into());
        }
        if let Some(map) = d2t
            && map.len() < n_vocab
        {
            return Err(format!(
                "DFlash2 d2t has {} entries, fewer than proposal vocab {n_vocab}",
                map.len()
            )
            .into());
        }
        let (vals_d, idx_d) = e.topk_rows(dl, nd, n_vocab, d2.top_k)?;
        let hproj_d = e.matmul(&d2.hidden_proj, rows, nd)?;
        let unary = e.dtoh(&vals_d)?;
        let mut cand = e.dtoh_u32(&idx_d)?;
        // memra#95: refuse a selector row the top-k could not fill, BEFORE the d2t remap.
        dflash2_guard_candidates(&cand, n_vocab, "dflash2 sampled proposal")?;
        // Trimmed-head remap — see the greedy arm. The q the walk reports is the softmax
        // over the candidate SET it actually proposed (ids are labels, not indices into a
        // distribution), so the rejection-verify contract is unchanged by the remap.
        if let Some(map) = d2t {
            for c in cand.iter_mut() {
                *c = map[*c as usize];
            }
        }
        let hproj = e.dtoh(&hproj_d)?;
        let mut draw = || {
            let u = crate::spec::host_u01(seed, *uctr);
            *uctr = uctr.wrapping_add(1);
            u
        };
        let (path, q_chosen, q_rows) =
            d2.walk_sampled(&unary, &cand, &hproj, anchor, nd, temp, &mut draw);
        Ok((path, q_chosen, cand, q_rows))
    }

    /// Sampled draft chain for the Rows families (T>0 twin of the greedy markov chain):
    /// slot k gets the markov bias of the PREVIOUS chain token added in place (when the
    /// head is armed — the sglang DSPARK worker's markov-corrected draft probs), then ONE
    /// draw from the row's FILTERED softmax (filter_stats -> device-stat gumbel perturb ->
    /// argmax into the chain buffer — the frspec eager-chain composition, stats kept on
    /// device so the chain stays sync-free like the greedy arm). Without a markov head the
    /// rows sample independently (the z-lab reference's T>0 arm for plain DFlash). `dl` is
    /// biased IN PLACE and retained by the caller: it is the accept walk's q source.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dspark_chain_sampled(
        &self,
        e: &Engine,
        dl: &mut CudaSlice<f32>,
        nd: usize,
        n_vocab: usize,
        anchor: u32,
        sp: &crate::spec::SpecSampling,
        sctr: &mut u32,
        // H4 confidence-policy stash (v0.100 train merge): Some = copy each slot's
        // markov prev-token embedding (the exact `w1` row the chain gathers) into a
        // [nd, rank] buffer — the same d2d stash the greedy chain carries, so the
        // confidence window sizes identically at T>0.
        mut conf_emb: Option<&mut CudaSlice<f32>>,
    ) -> Result<(Vec<u32>, DsparkDraftSample), Box<dyn std::error::Error>> {
        let mut chain_d = e.stream().alloc_zeros::<u32>(nd + 1)?;
        e.set_u32_one(&mut chain_d, anchor)?;
        let mut th_all = e.zeros(nd)?;
        let mut z_all = e.zeros(nd)?;
        let mut mx_all = e.zeros(nd)?;
        let mut pb = e.zeros(n_vocab)?;
        for k in 0..nd {
            if let Some(mk) = &self.markov {
                let mut f = e.uninit(mk.rank)?;
                e.gather_row_bf16(&mk.w1_bf16, &chain_d, k, &mut f, mk.rank)?;
                if let Some(ce) = conf_emb.as_deref_mut() {
                    let fv = e.view(&f, mk.rank);
                    e.copy_view_into(ce, k * mk.rank, &fv, mk.rank)?;
                }
                let bias = e.matmul(&mk.w2, &f, 1)?;
                e.add_row_inplace(dl, &bias, n_vocab, k * n_vocab)?;
            } else if let (Some(ce), Some(mk)) = (conf_emb.as_deref_mut(), &self.markov) {
                // MARKOV=0 arm still stashes the embedding for the confidence head —
                // the greedy chain's exact behavior.
                let mut f = e.uninit(mk.rank)?;
                e.gather_row_bf16(&mk.w1_bf16, &chain_d, k, &mut f, mk.rank)?;
                let fv = e.view(&f, mk.rank);
                e.copy_view_into(ce, k * mk.rank, &fv, mk.rank)?;
            }
            let rows_k = e.htod_i32(&[k as i32])?;
            let (mut th1, mut z1, mut mx1) = (e.zeros(1)?, e.zeros(1)?, e.zeros(1)?);
            e.filter_stats(
                dl, n_vocab, &rows_k, &mut th1, &mut z1, &mut mx1, n_vocab, 1, sp.temp, sp.top_k,
                sp.top_p, sp.min_p,
            )?;
            e.gumbel_perturb_filtered_col(
                dl, k, &mut pb, n_vocab, sp.seed, *sctr, sp.temp, &mx1, &th1, 0,
            )?;
            *sctr = sctr.wrapping_add(1);
            e.argmax_token_device_col(&pb, 0, n_vocab, &mut chain_d, k + 1)?;
            e.copy_into(&mut th_all, k, &th1, 1)?;
            e.copy_into(&mut z_all, k, &z1, 1)?;
            e.copy_into(&mut mx_all, k, &mx1, 1)?;
        }
        let chain = e.dtoh_u32(&chain_d)?;
        let (thv, zv, mxv) = (e.dtoh(&th_all)?, e.dtoh(&z_all)?, e.dtoh(&mx_all)?);
        let stats = (0..nd).map(|i| (mxv[i], thv[i], zv[i])).collect();
        Ok((
            chain[1..].to_vec(),
            DsparkDraftSample::Rows {
                th: th_all,
                z: z_all,
                stats,
            },
        ))
    }

    /// Family dispatch for the sampled proposal: Selector for DFlash2, Rows otherwise.
    /// Returns the drafted tokens (the round's `cand` tail) + the proposal record.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dspark_propose_sampled(
        &self,
        e: &Engine,
        dl: &mut CudaSlice<f32>,
        rows: &CudaSlice<f32>,
        nd: usize,
        n_vocab: usize,
        anchor: u32,
        sp: &crate::spec::SpecSampling,
        sctr: &mut u32,
        uctr: &mut u32,
        conf_emb: Option<&mut CudaSlice<f32>>,
        d2t: Option<&[u32]>,
    ) -> Result<(Vec<u32>, DsparkDraftSample), Box<dyn std::error::Error>> {
        if let Some(d2) = self.dflash2.as_ref() {
            // The confidence stash is a markov-family program; DFlash2 has no
            // accept-rate head (the policy resolver never arms it for this family).
            debug_assert!(
                conf_emb.is_none(),
                "conf_emb stash requested on a DFlash2 selector proposal"
            );
            let (path, q_chosen, cand, q_rows) = self.dflash2_propose_sampled(
                e, dl, rows, nd, n_vocab, anchor, sp.temp, sp.seed, uctr, d2t,
            )?;
            Ok((
                path,
                DsparkDraftSample::Selector {
                    cand,
                    q_rows,
                    q_chosen,
                    top_k: d2.top_k,
                },
            ))
        } else {
            self.dspark_chain_sampled(e, dl, nd, n_vocab, anchor, sp, sctr, conf_emb)
        }
    }

    /// FIRST-LIGHT forward (oracle contract): full non-causal attention over
    /// [ctx_features ; block], NO draft KV cache, NO sliding window (the oracle bypasses
    /// the reference mask machinery the same way — window/caching land in the round arm).
    ///
    /// `target_hidden`: [ctx, n_taps*hidden] (f32, device)  — raw tapped states.
    /// `noise_emb`:     [block, hidden] — target embed rows for [accepted, MASK x b-1].
    /// `pos`:           absolute positions for ctx rows THEN block rows (ctx+block i32).
    /// Returns final normed hidden [block, hidden] (feed target lm_head for draft logits).
    /// ctx features for `t` tapped rows: hidden_norm(fc(taps)) — the drafter's context
    /// representation, cacheable across rounds (append-only in committed-token order).
    pub fn ctx_features(
        &self,
        e: &Engine,
        taps: &CudaSlice<f32>,
        t: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let c = &self.cfg;
        let n_taps = c.target_layer_ids.len();
        let fc_out = self.mm(e, &self.fc, taps, t, n_taps * c.hidden, c.hidden)?;
        let mut out = e.uninit(t * c.hidden)?;
        e.rms_norm(&fc_out, &self.hidden_norm, &mut out, c.hidden, t, c.eps)?;
        Ok(out)
    }

    pub fn forward(
        &self,
        e: &Engine,
        target_hidden: &CudaSlice<f32>,
        noise_emb: &CudaSlice<f32>,
        pos: &[i32],
        ctx: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let ctx_f = self.ctx_features(e, target_hidden, ctx)?;
        if let Ok(dir) = std::env::var("MEMRA_DFLASH_DUMP") {
            let v = e.dtoh(&ctx_f)?;
            let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            std::fs::write(format!("{dir}/memra-ctx_features.f32"), bytes)?;
        }
        self.forward_block(e, &ctx_f, noise_emb, pos, ctx)
    }

    /// Block forward over PRECOMPUTED ctx features (the round arm's entry: features are
    /// cached across rounds; only the block work repeats).
    pub fn forward_block(
        &self,
        e: &Engine,
        ctx_f: &CudaSlice<f32>,
        noise_emb: &CudaSlice<f32>,
        pos: &[i32],
        ctx: usize,
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let c = &self.cfg;
        let (h, nh, nkv, hd) = (c.hidden, c.n_head, c.n_kv, c.head_dim);
        let b = c.block_size;
        assert_eq!(pos.len(), ctx + b, "pos covers ctx rows then block rows");

        let pos_blk = e.htod_i32(&pos[ctx..])?;

        let mut x = e.clone_dtod(noise_emb)?; // [b, hidden] residual stream
        for (li, l) in self.layers.iter().enumerate() {
            // input_layernorm on the block rows only (ctx features are norm-free per ref:
            // k/v project the SAME ctx_f every layer, un-layernormed).
            let mut xn = e.uninit(b * h)?;
            e.rms_norm(&x, &l.ln_in, &mut xn, h, b, c.eps)?;
            // DFlash2: dynamic conv WRAPS attention — q/k_noise/v_noise all project the
            // CONVOLVED block rows (reference decoder layer: prepare -> self_attn ->
            // finish, all inside the residual branch). ctx_f is never convolved.
            let mut attn_dyn: Option<CudaSlice<f32>> = None;
            if let Some(d2) = &self.dflash2 {
                let (xc, dyn_) = self.d2_conv_prepare(e, &d2.attn_conv[li], &xn, b)?;
                xn = xc;
                attn_dyn = Some(dyn_);
            }

            // q from block; k/v from [ctx_f ; block-normed]
            let q0 = self.mm(e, &l.wq, &xn, b, h, nh * hd)?;
            let k0c = self.mm(e, &l.wk, ctx_f, ctx, h, nkv * hd)?;
            let v0c = self.mm(e, &l.wv, ctx_f, ctx, h, nkv * hd)?;
            let k0b = self.mm(e, &l.wk, &xn, b, h, nkv * hd)?;
            let v0b = self.mm(e, &l.wv, &xn, b, h, nkv * hd)?;

            // per-head q/k rms norm (v passes through: ones weight trick not needed — the
            // qkv kernel norms rq+rk rows; concatenate k first).
            let mut k0 = e.uninit((ctx + b) * nkv * hd)?;
            e.copy_into(&mut k0, 0, &k0c, ctx * nkv * hd)?;
            e.copy_into(&mut k0, ctx * nkv * hd, &k0b, b * nkv * hd)?;
            let mut v = e.uninit((ctx + b) * nkv * hd)?;
            e.copy_into(&mut v, 0, &v0c, ctx * nkv * hd)?;
            e.copy_into(&mut v, ctx * nkv * hd, &v0b, b * nkv * hd)?;

            if li == 0
                && let Ok(dir) = std::env::var("MEMRA_DFLASH_DUMP")
            {
                let v = e.dtoh(&q0)?;
                let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                std::fs::write(format!("{dir}/memra-l0_q0.f32"), bytes)?;
            }
            let mut q = e.uninit(b * nh * hd)?;
            let mut k = e.uninit((ctx + b) * nkv * hd)?;
            // rms over head_dim rows: q has b*nh rows, k has (ctx+b)*nkv rows.
            e.rms_norm(&q0, &l.q_norm, &mut q, hd, b * nh, c.eps)?;
            if li == 0
                && let Ok(dir) = std::env::var("MEMRA_DFLASH_DUMP")
            {
                let v = e.dtoh(&q)?;
                let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                std::fs::write(format!("{dir}/memra-l0_qn.f32"), bytes)?;
            }
            e.rms_norm(&k0, &l.k_norm, &mut k, hd, (ctx + b) * nkv, c.eps)?;

            // rope: q at block positions, k at ctx-then-block positions (absolute).
            let norope = std::env::var("MEMRA_DFLASH_NOROPE").is_ok();
            if !norope {
                self.rope_rows(e, &mut q, &pos_blk, nh, b)?;
            }
            if li == 0
                && let Ok(dir) = std::env::var("MEMRA_DFLASH_DUMP")
            {
                let dump = |name: &str,
                            t: &cudarc::driver::CudaSlice<f32>|
                 -> Result<(), Box<dyn std::error::Error>> {
                    let v = e.dtoh(t)?;
                    let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                    std::fs::write(format!("{dir}/memra-l0_{name}.f32"), bytes)?;
                    Ok(())
                };
                dump("xn", &xn)?;
                dump("q_prerope", &q)?;
            }
            // k rows are laid out [row, nkv, hd] with row-major tokens — rope_neox expects
            // (n_heads, n_tokens); ctx and block ropes run as one call over ctx+b tokens.
            let pos_all = e.htod_i32(pos)?;
            if !norope {
                self.rope_rows(e, &mut k, &pos_all, nkv, ctx + b)?;
            }

            // full non-causal attention: every block query sees all ctx+b keys.
            let mut attn = e.uninit(b * nh * hd)?;
            let scale = 1.0f32 / (hd as f32).sqrt();
            // NAIVE SDPA: the block attention stays on it. The attn maxdiff 0.34 once read as
            // fa_prefill's non-causal T != T_kv arm being broken was its bf16 mma class against
            // an f32 torch oracle, not a mask bug (jsonl 2026-07-13: the found_bug row, then the
            // "fa arm ADOPTED" row). The fa arm was removed on door hygiene: no decide-by, never
            // served, no bf16-class parity receipt. It returns only with that parity receipt
            // (FLAGS.md, removed doors 2026-11-03; darklanes VERDICT:dflash-fa-door-removed).
            // The 16 x (ctx+16) block attention is tiny.
            if self.dflash2.is_some() && c.layer_sliding[li] {
                // DFlash2 non-causal symmetric window (config is_causal=false, all
                // layers sliding). The kernel masks only keys OLDER than
                // q_pos-(window-1); the future side (k - q < window) never binds
                // because keys reach at most q_pos + block <= q_pos + window
                // (asserted at load). Positions must be contiguous — q_pos is derived
                // in-kernel as (T_kv - T) + qt.
                debug_assert!(pos.windows(2).all(|w| w[1] == w[0] + 1));
                d2_windowed_attn(
                    e,
                    &q,
                    &k,
                    &v,
                    &mut attn,
                    hd,
                    nh,
                    nkv,
                    b,
                    ctx + b,
                    scale,
                    c,
                    0,
                )?;
            } else {
                e.sdpa_naive(&q, &k, &v, &mut attn, hd, nh, nkv, b, ctx + b, scale, false)?;
            }

            let mut o = self.mm(e, &l.wo, &attn, b, nh * hd, h)?;
            if let (Some(d2), Some(dyn_)) = (&self.dflash2, &attn_dyn) {
                o = self.d2_conv_finish(e, &d2.attn_conv[li], &o, dyn_, b)?;
            }
            let mut x1 = e.uninit(b * h)?;
            e.add(&o, &x, &mut x1, b * h)?;
            if li == 0
                && let Ok(dir) = std::env::var("MEMRA_DFLASH_DUMP")
            {
                let dump = |name: &str,
                            t: &cudarc::driver::CudaSlice<f32>|
                 -> Result<(), Box<dyn std::error::Error>> {
                    let v = e.dtoh(t)?;
                    let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                    std::fs::write(format!("{dir}/memra-l0_{name}.f32"), bytes)?;
                    Ok(())
                };
                dump("q", &q)?;
                dump("k", &k)?;
                dump("attn", &attn)?;
                dump("x1", &x1)?;
            }

            // mlp (DFlash2: the same conv wrap — prepare on the post-ln rows, mlp on
            // the convolved rows, finish on the mlp output, then the residual add)
            let mut x1n = e.uninit(b * h)?;
            e.rms_norm(&x1, &l.ln_post, &mut x1n, h, b, c.eps)?;
            let mut mlp_dyn: Option<CudaSlice<f32>> = None;
            if let Some(d2) = &self.dflash2 {
                let (xc, dyn_) = self.d2_conv_prepare(e, &d2.mlp_conv[li], &x1n, b)?;
                x1n = xc;
                mlp_dyn = Some(dyn_);
            }
            let gate = self.mm(e, &l.w_gate, &x1n, b, h, c.n_ff)?;
            let up_ = self.mm(e, &l.w_up, &x1n, b, h, c.n_ff)?;
            let mut act = e.uninit(b * c.n_ff)?;
            e.silu_mul(&gate, &up_, &mut act, b * c.n_ff)?;
            let mut down = self.mm(e, &l.w_down, &act, b, c.n_ff, h)?;
            if let (Some(d2), Some(dyn_)) = (&self.dflash2, &mlp_dyn) {
                down = self.d2_conv_finish(e, &d2.mlp_conv[li], &down, dyn_, b)?;
            }
            let mut x2 = e.uninit(b * h)?;
            e.add(&down, &x1, &mut x2, b * h)?;
            x = x2;
            if let Ok(dir) = std::env::var("MEMRA_DFLASH_DUMP") {
                let v = e.dtoh(&x)?;
                let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                std::fs::write(format!("{dir}/memra-layer{li}_out.f32"), bytes)?;
            }
        }
        let mut out = e.uninit(b * h)?;
        e.rms_norm(&x, &self.norm, &mut out, h, b, c.eps)?;
        Ok(out)
    }
}

/// Draft KV cache (round-cost fix, 2026-07-13): per-layer normed+roped ctx K and raw ctx V,
/// append-only in committed order. Block K/V land TRANSIENTLY at [len..len+b] each round
/// (never committed — the reference crops them identically). Kills the per-round full-ctx
/// projection recompute (first light was O(ctx)/round -> 7 tok/s).
pub struct DflashKv {
    pub k: Vec<CudaSlice<f32>>, // per layer [cap + block, nkv*hd]
    pub v: Vec<CudaSlice<f32>>,
    pub len: usize,
    pub cap: usize,
    /// Trailing rows the drafter can still observe (`DflashCfg::window_rows`, `usize::MAX` for a
    /// drafter with no sliding layer). Carried on the KV, not recomputed at call sites, so an
    /// export and an import cannot disagree about the geometry (`DsparkSpecSession::
    /// draft_tail_rows`). Every sum or product on it must saturate or be checked (memra#1159).
    window_rows: usize,
    /// `n_kv * head_dim * size_of::<f32>()` — the row unit for tail copies.
    row_bytes: usize,
    /// LIVE RING (memra#249 lever 13, `MEMRA_DFLASH_KV_RING`): the logical row held at
    /// PHYSICAL row 0. Every reader and writer addresses `logical - base`. The drafter's
    /// windowed attention never reads below `len + 1 - sliding_window` (`sdpa_naive_w_lo`'s
    /// `kv_lo`), so rows older than the trailing window are dead weight: a 45k-token request
    /// held 1.8 GB of draft KV for 84 MB of use, charged to admission at 1,856 B/token. With the
    /// ring the buffer is `phys_rows` long and `ensure_room` compacts the trailing window to
    /// the front (one D2D copy per layer every ~window rows). Door OFF: `base` is always 0,
    /// `phys_rows == cap + block`, nothing compacts, and every path is the pre-lane program.
    base: usize,
    /// Physical rows allocated per layer (`cap + block` with the door off).
    phys_rows: usize,
    /// Lowest logical row that must stay resident: a pending prefix capture's `pos - window`,
    /// so the worker's later `export_tail(pos)` still finds its rows. `None` = no pin.
    pin: Option<usize>,
    /// SOFT KEEP (memra#1093, the DSpark-pool rewind): the lowest logical row of a published
    /// boundary's drafter window, `boundary - window_rows`, kept so a parked session can rewind
    /// to that boundary (`rewind_to`). Unlike `pin` it never allocates: when honoring it would
    /// force a `Grow`, `ensure_room` drops it and compacts as if it were absent, and the session
    /// simply cannot rewind (`ring_keep_plan`). A compaction that honors it moves more rows
    /// through its per-layer scratch and comes sooner. `None` = nothing kept.
    keep: Option<usize>,
    /// CONTEXT FLOOR (lane/spec-exclusions-20260902): the first ctx row that EXISTS. `0` on
    /// every cold-primed KV and every full-tail import (the pre-lane shape). A COLD-DRAFTER
    /// KV (`new_cold_at`) or a short-tail import (`from_tail` of a tail whose exporter had
    /// a floor) owns rows only from here up; the round attention's window floor is raised
    /// to it (`d2_windowed_attn`), so the rows below are never read, and an export never
    /// publishes them (`export_tail` starts at the floor). The drafter then simply sees a
    /// shorter context, which can move ACCEPTANCE, never output — verify arbitrates.
    floor: usize,
}

/// What the dspark cold prime should retain for the cross-request prefix cache, and WHERE it
/// cuts (lane/dspark-boundary-capture, memra#248).
///
/// One argument instead of a `bool` plus an `Option`, because the two were never independent:
/// a cut with no capture is meaningless, and the pair could express it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DsparkCapture {
    /// No capture. The prefix-cache-disabled byte path: one `prime_cache` call, no snapshot.
    Off,
    /// Capture at prompt end. The server asks for it only when the prompt end is itself on the
    /// prime grid or the prompt is too short for a grid entry (`dspark_cold_capture`).
    PromptEnd,
    /// Capture at this render-stable boundary: stop the prime there, snapshot, then prime the
    /// rest of the prompt onto the same cache. MUST be on the prime grid (the split is
    /// bit-identical to a monolithic prime only there) - the engine refuses it otherwise.
    Boundary(usize),
}

/// Where a dspark cold prime STOPS to take its prefix-cache capture (lane/
/// dspark-boundary-capture, memra#248). `Ok(None)` = the shipped monolithic prime with the
/// capture at prompt end; `Ok(Some(b))` = split the prime at `b`, snapshot, then prime the
/// rest onto the same cache.
///
/// REFUSES an off-grid boundary rather than honouring it. A two-call prime split at `L` is
/// bit-identical to the monolithic prime when `L % gdn_chunk_size() == 0` and diverges from
/// row `L` onward when it is not (measured, q38 trunk, research/multiturn-cache-20260821/
/// LONGCTX-EXACTNESS-20260821.md: splits 8256/15200 exact, splits 607/8263/15227 diverge from
/// row L). An off-grid split is therefore a SILENT numerical change, and the one thing a
/// caller must never be able to do by accident.
///
/// A boundary at or past the prompt end, or at 0, is not a split at all and falls back to the
/// prompt-end capture — the caller asked for something the prompt does not contain.
/// Where a RESUME prime (a restored session priming its suffix) splits so the new turn's
/// render-stable boundary can be captured as a fresh cache entry (memra#257).
///
/// `capture` carries the ABSOLUTE boundary of the whole new prompt (the worker's
/// `plain_checkpoint_boundary`); `pos0` is the restored trunk length; `tp` the suffix length.
/// Returns the split as a SUFFIX-LOCAL offset, or `None` when nothing is worth capturing:
///
/// * not a `Boundary` request (PromptEnd never captures on resume — a cut inside the
///   rendered generation header is the #248 bug, and the restored entry already exists);
/// * the boundary is not strictly inside the suffix (`pos0 < b < pos0 + tp`): at or before
///   `pos0` the entry restored FROM already covers it, at `tp` it is the header cut;
/// * either half would be shorter than `PRIME_MIN_T` — `prime_cache` has no tokenwise
///   tap-filling twin, so a sub-minimum half would leave draft taps unfilled.
///
/// Errors, like `dspark_boundary_split`, only on an off-grid boundary: the two-call prime is
/// bit-identical to the monolithic one iff the split row is a multiple of the GDN chunk, and
/// an off-grid split is a silent numerical change, never a fallback.
pub(crate) fn dspark_resume_split(
    capture: DsparkCapture,
    pos0: usize,
    tp: usize,
    grid: usize,
) -> Result<Option<usize>, Box<dyn std::error::Error>> {
    let DsparkCapture::Boundary(b) = capture else {
        return Ok(None);
    };
    if b <= pos0 || b >= pos0 + tp {
        return Ok(None);
    }
    let l = b - pos0;
    let min = crate::hybrid_forward::PRIME_MIN_T;
    if l < min || tp - l < min {
        return Ok(None);
    }
    if grid == 0 || b % grid != 0 {
        return Err(format!(
            "dspark resume capture at {b} is off the prime grid {grid} — an off-grid split \
             changes the WY fold grid and diverges from row {b} on"
        )
        .into());
    }
    Ok(Some(l))
}

pub(crate) fn dspark_boundary_split(
    capture: DsparkCapture,
    tp: usize,
    grid: usize,
) -> Result<Option<usize>, Box<dyn std::error::Error>> {
    let DsparkCapture::Boundary(b) = capture else {
        return Ok(None);
    };
    if b == 0 || b >= tp {
        return Ok(None);
    }
    if grid == 0 || b % grid != 0 {
        return Err(format!(
            "dspark boundary capture at {b} is off the prime grid {grid} — an off-grid split \
             changes the WY fold grid and diverges from row {b} on"
        )
        .into());
    }
    Ok(Some(b))
}

/// The draft KV keeps only its trailing window resident (memra#249 lever 13). Default ON
/// since 2026-09-07 on the 5090 lane receipt (memra#301: byte-identical to the cold oracle
/// over three boots of the four-turn restore chain and over a 22.9k-prompt / 2,600-token
/// greedy decode with 13 compactions on the request path; a 30k-prompt session holds 166 MB
/// instead of 1.2 GB). `MEMRA_DFLASH_KV_RING=0` is the rollback seam: the pre-lane program
/// exactly (base 0, `phys_rows == cap + block`, nothing compacts).
pub fn dflash_kv_ring_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MEMRA_DFLASH_KV_RING").as_deref() != Ok("0"))
}

/// What `ensure_room` does before `add` rows land at logical `len`, given the ring geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RingPlan {
    /// The rows fit: write at `len - base`.
    Fits,
    /// Move logical rows `[keep_from, len)` to physical row 0, then `base = keep_from`.
    Compact { keep_from: usize },
    /// Even the rows that must stay do not fit with `add`: reallocate `phys_rows` rows,
    /// carrying logical `[keep_from, len)` to the front.
    Grow { keep_from: usize, phys_rows: usize },
}

/// Pure ring arithmetic, tested on its own. `keep_from` never drops below `base` (those rows
/// are already gone), never below `len - window_rows` (the drafter still reads them), and
/// never below `pin` (a pending capture will export them). Numerics are untouched by
/// construction: the attention kernel's window bound excludes every row below
/// `len + 1 - sliding_window`, and `window_rows = sliding_window + block` keeps at least
/// that many, so the physical window is a superset of what any query can read.
pub(crate) fn ring_plan(
    len: usize,
    base: usize,
    phys_rows: usize,
    window_rows: usize,
    add: usize,
    pin: Option<usize>,
) -> RingPlan {
    debug_assert!(len >= base, "ring: len {len} below base {base}");
    let used = len - base;
    if used + add <= phys_rows {
        return RingPlan::Fits;
    }
    let mut keep_from = len.saturating_sub(window_rows);
    if let Some(pin) = pin {
        keep_from = keep_from.min(pin);
    }
    let keep_from = keep_from.max(base);
    let kept = len - keep_from;
    if kept + add <= phys_rows && keep_from > base {
        RingPlan::Compact { keep_from }
    } else {
        // Reallocate with a full window of slack past the rows that must stay, so the next
        // compaction is a window away rather than immediate. Saturating: a windowless drafter's
        // `usize::MAX` window wrapped the plain sum to one row short of the write (memra#1159).
        // That KV is sized `cap + block` and never gets here. If one did, the plan would be
        // `usize::MAX` rows and `dflash_kv_plane_words` would refuse the grow by name.
        RingPlan::Grow {
            keep_from,
            phys_rows: (kept + add).saturating_add(window_rows),
        }
    }
}

/// `ring_plan` with the soft keep (`DflashKv::keep`) folded in. Returns the plan and whether the
/// keep survives it. The keep lowers `keep_from` like a pin only when that costs no allocation:
/// if the plan with the keep differs from the plan without it and is a `Grow`, the keep is
/// dropped and the plan without it runs unchanged. A keep below `base` is already lost (those
/// rows are gone).
pub(crate) fn ring_keep_plan(
    len: usize,
    base: usize,
    phys_rows: usize,
    window_rows: usize,
    add: usize,
    pin: Option<usize>,
    keep: Option<usize>,
) -> (RingPlan, bool) {
    let hard = ring_plan(len, base, phys_rows, window_rows, add, pin);
    let Some(keep) = keep.filter(|&k| k >= base) else {
        return (hard, false);
    };
    let lowest = pin.map_or(keep, |p| p.min(keep));
    let soft = ring_plan(len, base, phys_rows, window_rows, add, Some(lowest));
    if soft != hard && matches!(soft, RingPlan::Grow { .. }) {
        (hard, false)
    } else {
        (soft, true)
    }
}

/// Why a drafter cannot rewind to `pos` and still equal a cold prime of the first `pos` tokens,
/// or `None` when it can. A round at any later context reads rows `>= pos - window_rows` (every
/// DFlash2 draft layer is sliding; a windowless drafter never compacts, its `base` stays 0) and the
/// suffix prime rewrites everything from `pos` up, so the rows `[pos - window_rows, pos)` the
/// prime of those tokens wrote are all the cold drafter has that matters. They must still be
/// resident (`base`), and they must all exist (`floor`: a cold-drafter KV owns no rows below its
/// floor, where a cold prime has real ones).
pub(crate) fn dkv_rewind_refusal(
    pos: usize,
    len: usize,
    base: usize,
    floor: usize,
    window_rows: usize,
) -> Option<&'static str> {
    let lo = pos.saturating_sub(window_rows);
    if pos > len {
        Some("the rewind point is past the drafter's length")
    } else if floor > lo {
        Some("the drafter has a context floor inside the rewind window")
    } else if base > lo {
        Some("the drafter ring compacted past the rewind window")
    } else {
        None
    }
}

/// Physical rows one DflashKv holds for a request context cap: two windows plus a block
/// under the ring (so a compaction lands once per window of decode, never on consecutive
/// rounds; never more than the door-off size for a short cap), the whole cap plus a block
/// with the ring off. ONE definition, shared by the allocation (`DflashKv::new`) and the
/// admission charge (`dflash_kv_resident_bytes`).
///
/// A drafter with no sliding layer (`sliding_window = usize::MAX`) reads every row, so its
/// ring is the door-off size. The arithmetic saturates for that window: the plain
/// `2 * window_rows + block` wrapped to `block - 2` rows (5 for a block of 7), and the first
/// prime ingest overran the grow that followed (memra#1159).
pub fn dflash_kv_phys_rows(cfg: &DflashCfg, cap: usize, ring_on: bool) -> usize {
    let window_rows = cfg.window_rows();
    if ring_on {
        window_rows
            .saturating_mul(2)
            .saturating_add(cfg.block_size)
            .min(cap + cfg.block_size)
    } else {
        cap + cfg.block_size
    }
}

/// f32 words in one K or V plane of `rows` rows of `row_words` each, checked: a row count
/// whose plane size overflows is a named error, never a wrapped allocation (memra#1159).
/// `DflashKv::new`, `DflashKv::grow_cap` and the ring grow all size their planes here.
pub(crate) fn dflash_kv_plane_words(rows: usize, row_words: usize) -> Result<usize, String> {
    rows.checked_mul(row_words)
        .ok_or_else(|| format!("draft kv plane of {rows} rows x {row_words} words overflows"))
}

/// Bytes one DflashKv holds resident for a request context cap (K and V, f32, every draft
/// layer): the per-session draft-plane charge admission makes for a dspark request
/// (memra#302). With the ring on this is a constant for any prompt above two windows
/// (170 MB at the q38 DFlash2 geometry), except for a drafter with no sliding layer, whose
/// ring is `cap + block` rows, so its charge grows with the cap (40,960 B per row at the q38
/// geometry). With the ring off it grows with the cap, which is what the pre-lane program
/// allocated and never charged.
pub fn dflash_kv_resident_bytes(cfg: &DflashCfg, cap: usize, ring_on: bool) -> usize {
    dflash_kv_phys_rows(cfg, cap, ring_on)
        * cfg.n_kv
        * cfg.head_dim
        * std::mem::size_of::<f32>()
        * 2
        * cfg.n_layer
}

impl DflashDraft {
    /// The admission charge for one session of this drafter at `cap` under the live ring
    /// door (see `dflash_kv_resident_bytes`).
    pub fn resident_kv_bytes(&self, cap: usize) -> usize {
        dflash_kv_resident_bytes(&self.cfg, cap, dflash_kv_ring_on())
    }
}

impl DflashKv {
    /// Allocated draft K/V data planes, including the reserved append window.
    pub fn kv_plane_bytes(&self) -> usize {
        self.k
            .iter()
            .chain(&self.v)
            .map(|plane| plane.len() * 4)
            .sum()
    }
    pub fn new(
        e: &Engine,
        cfg: &DflashCfg,
        cap: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let rowsz = cfg.n_kv * cfg.head_dim;
        let window_rows = cfg.window_rows();
        let phys_rows = dflash_kv_phys_rows(cfg, cap, dflash_kv_ring_on());
        let words = dflash_kv_plane_words(phys_rows, rowsz)?;
        let mut k = Vec::with_capacity(cfg.n_layer);
        let mut v = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer {
            k.push(e.uninit(words)?);
            v.push(e.uninit(words)?);
        }
        Ok(Self {
            k,
            v,
            len: 0,
            cap,
            window_rows,
            row_bytes: rowsz * std::mem::size_of::<f32>(),
            base: 0,
            phys_rows,
            pin: None,
            keep: None,
            floor: 0,
        })
    }

    /// Physical row of a logical row. Debug-asserts the row is resident.
    #[inline]
    pub(crate) fn phys(&self, logical: usize) -> usize {
        debug_assert!(
            logical >= self.base,
            "draft kv: logical row {logical} below the ring base {}",
            self.base
        );
        logical - self.base
    }

    /// The floor the attention kernel sees: rows below `base` are not resident, so the
    /// physical floor is `max(floor, base) - base`.
    #[inline]
    pub(crate) fn phys_floor(&self) -> usize {
        self.floor.max(self.base) - self.base
    }

    /// A pending prefix capture at logical `pos` needs `[pos - window_rows, pos)` to survive
    /// compaction until the worker exports the tail; `None` releases it.
    pub(crate) fn set_pin(&mut self, pos: Option<usize>) {
        self.pin = pos.map(|p| p.saturating_sub(self.window_rows));
    }

    /// Keep `[pos - window_rows, pos)` while that forces no allocation (the soft keep, see the
    /// field), so the session can later `rewind_to(pos)`. `None` releases it.
    pub(crate) fn set_keep(&mut self, pos: Option<usize>) {
        self.keep = pos.map(|p| p.saturating_sub(self.window_rows));
    }

    /// Cut the drafter back to `pos` rows, the state a cold prime of the first `pos` tokens
    /// leaves (`dkv_rewind_refusal` states when that holds). Rows `>= pos` become unreadable
    /// garbage the next ingest overwrites, exactly as after `len` was last that value.
    pub(crate) fn rewind_to(&mut self, pos: usize) -> Result<(), &'static str> {
        if let Some(why) =
            dkv_rewind_refusal(pos, self.len, self.base, self.floor, self.window_rows)
        {
            return Err(why);
        }
        self.len = pos;
        self.keep = None;
        Ok(())
    }

    /// Raise the drafter's logical cap to `cap` (memra#1093, the DSpark-pool grow: a parked
    /// session resumed by a request whose cap is larger than the one it was primed for). The
    /// physical planes become what `new` allocates for `cap` (`dflash_kv_phys_rows`) when that is
    /// more than they hold (with the ring on, only for a cap under two windows; a KV the ring
    /// already grew keeps its larger planes). The resident rows `[base, len)` move to the front of
    /// the new planes unchanged, so every logical row reads the same bytes and the ring geometry
    /// (`base`, `window_rows`, `floor`, `pin`, `keep`) carries over. The new planes are all
    /// allocated and filled before the old ones are replaced: an `Err` leaves the KV as it was.
    /// A no-op when `cap` is not larger.
    pub(crate) fn grow_cap(
        &mut self,
        e: &Engine,
        cfg: &DflashCfg,
        cap: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if cap <= self.cap {
            return Ok(());
        }
        let rows = dflash_kv_phys_rows(cfg, cap, dflash_kv_ring_on());
        if rows > self.phys_rows {
            let rowsz = self.row_bytes / std::mem::size_of::<f32>();
            let live = (self.len - self.base) * rowsz;
            let words = dflash_kv_plane_words(rows, rowsz)?;
            let mut k = Vec::with_capacity(self.k.len());
            let mut v = Vec::with_capacity(self.v.len());
            for li in 0..self.k.len() {
                let mut nk = e.uninit(words)?;
                let mut nv = e.uninit(words)?;
                if live > 0 {
                    e.copy_range_into(&mut nk, 0, &self.k[li], 0, live)?;
                    e.copy_range_into(&mut nv, 0, &self.v[li], 0, live)?;
                }
                k.push(nk);
                v.push(nv);
            }
            self.k = k;
            self.v = v;
            self.phys_rows = rows;
        }
        self.cap = cap;
        Ok(())
    }

    /// Make room for `add` rows at logical `len` (memra#249 lever 13). Door off: a no-op,
    /// because `phys_rows == cap + block` and `ingest_ctx` already refuses past `cap`.
    pub(crate) fn ensure_room(
        &mut self,
        e: &Engine,
        add: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if !dflash_kv_ring_on() {
            return Ok(());
        }
        let rowsz = self.row_bytes / std::mem::size_of::<f32>();
        let (plan, keep_survives) = ring_keep_plan(
            self.len,
            self.base,
            self.phys_rows,
            self.window_rows,
            add,
            self.pin,
            self.keep,
        );
        if !keep_survives {
            self.keep = None;
        }
        match plan {
            RingPlan::Fits => Ok(()),
            RingPlan::Compact { keep_from } => {
                let kept = self.len - keep_from;
                let src = (keep_from - self.base) * rowsz;
                // Overlapping D2D moves are not defined for the copy helper: bounce through a
                // scratch buffer per layer (84 MB per K/V at the q38 geometry, ~1 ms).
                for li in 0..self.k.len() {
                    let mut tk = e.uninit(kept * rowsz)?;
                    let mut tv = e.uninit(kept * rowsz)?;
                    e.copy_range_into(&mut tk, 0, &self.k[li], src, kept * rowsz)?;
                    e.copy_range_into(&mut tv, 0, &self.v[li], src, kept * rowsz)?;
                    e.copy_range_into(&mut self.k[li], 0, &tk, 0, kept * rowsz)?;
                    e.copy_range_into(&mut self.v[li], 0, &tv, 0, kept * rowsz)?;
                }
                eprintln!(
                    "[dflash-kv-ring] compact keep_from={keep_from} kept={kept} phys_rows={}",
                    self.phys_rows
                );
                self.base = keep_from;
                Ok(())
            }
            RingPlan::Grow {
                keep_from,
                phys_rows,
            } => {
                let kept = self.len - keep_from;
                let src = (keep_from - self.base) * rowsz;
                let words = dflash_kv_plane_words(phys_rows, rowsz)?;
                for li in 0..self.k.len() {
                    let mut nk = e.uninit(words)?;
                    let mut nv = e.uninit(words)?;
                    if kept > 0 {
                        e.copy_range_into(&mut nk, 0, &self.k[li], src, kept * rowsz)?;
                        e.copy_range_into(&mut nv, 0, &self.v[li], src, kept * rowsz)?;
                    }
                    self.k[li] = nk;
                    self.v[li] = nv;
                }
                eprintln!(
                    "[dflash-kv-ring] grow keep_from={keep_from} kept={kept} phys_rows={phys_rows} (was {})",
                    self.phys_rows
                );
                self.base = keep_from;
                self.phys_rows = phys_rows;
                Ok(())
            }
        }
    }

    pub fn new_cold_at(
        e: &Engine,
        cfg: &DflashCfg,
        cap: usize,
        pos: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if pos > cap {
            return Err(
                format!("cold drafter position {pos} exceeds the session cap {cap}").into(),
            );
        }
        let mut kv = Self::new(e, cfg, cap)?;
        let rowsz = kv.row_bytes / std::mem::size_of::<f32>();
        let zero_from = pos.saturating_sub(kv.window_rows);
        if dflash_kv_ring_on() {
            // The ring holds logical rows from `zero_from`; the whole physical window below
            // `pos` is the zero-filled region.
            kv.base = zero_from;
        }
        if zero_from < pos {
            let (z0, z1) = (kv.phys(zero_from), kv.phys(pos));
            for li in 0..kv.k.len() {
                e.memset_zeros_view(&mut kv.k[li].slice_mut(z0 * rowsz..z1 * rowsz))?;
                e.memset_zeros_view(&mut kv.v[li].slice_mut(z0 * rowsz..z1 * rowsz))?;
            }
        }
        kv.len = pos;
        kv.floor = pos;
        Ok(kv)
    }

    /// The first ctx row this KV owns (doc on the field): `0` unless the KV was born as a
    /// cold drafter or imported from a short (floor-bearing) tail.
    pub fn floor(&self) -> usize {
        self.floor
    }
}

impl DflashDraft {
    /// Ingest `t` NEW ctx-feature rows (committed order, absolute positions `pos_new`) into
    /// the draft KV: per layer k/v projections + k head-norm + rope, appended at kv.len.
    pub fn ingest_ctx(
        &self,
        e: &Engine,
        kv: &mut DflashKv,
        feats: &CudaSlice<f32>,
        pos_new: &[i32],
        t: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let c = &self.cfg;
        let (h, nkv, hd) = (c.hidden, c.n_kv, c.head_dim);
        assert!(kv.len + t <= kv.cap, "draft kv overflow");
        kv.ensure_room(e, t)?;
        let at = kv.phys(kv.len) * nkv * hd;
        let pos_d = e.htod_i32(pos_new)?;
        for (li, l) in self.layers.iter().enumerate() {
            let k0 = self.mm(e, &l.wk, feats, t, h, nkv * hd)?;
            let v0 = self.mm(e, &l.wv, feats, t, h, nkv * hd)?;
            let mut kn = e.uninit(t * nkv * hd)?;
            e.rms_norm(&k0, &l.k_norm, &mut kn, hd, t * nkv, c.eps)?;
            self.rope_rows(e, &mut kn, &pos_d, nkv, t)?;
            e.copy_into(&mut kv.k[li], at, &kn, t * nkv * hd)?;
            e.copy_into(&mut kv.v[li], at, &v0, t * nkv * hd)?;
        }
        kv.len += t;
        Ok(())
    }

    /// Block forward over the CACHED ctx KV: only the 16 block rows are projected per layer;
    /// block K/V land transiently at kv[len..len+b]. Bit-class-identical to forward_block
    /// (same kernels, same per-row programs; ONLY the ctx K/V recompute is cached).
    pub fn forward_round(
        &self,
        e: &Engine,
        kv: &mut DflashKv,
        noise_emb: &CudaSlice<f32>,
        pos_block: &[i32],
    ) -> Result<CudaSlice<f32>, Box<dyn std::error::Error>> {
        let c = &self.cfg;
        let (h, nh, nkv, hd) = (c.hidden, c.n_head, c.n_kv, c.head_dim);
        let b = c.block_size;
        assert_eq!(pos_block.len(), b);
        let ctx = kv.len;
        // Ring: the block's transient rows land past the resident window; make room first,
        // then address everything physically. `ctx` stays logical for the rope positions.
        kv.ensure_room(e, b)?;
        // Only the DFlash2 windowed arm (`d2_windowed_attn`) honors a context floor; the other
        // arm attends every resident row, so a floor-bearing KV there would draft over rows it
        // never owned. The worker builds none (with the right window a cold-drafter conversion
        // and a floored tail are both refused for these drafters); refuse rather than draft
        // over them (memra#1159).
        if self.dflash2.is_none() && kv.floor > 0 {
            return Err(format!(
                "draft kv has a context floor at {} but this drafter's round attention reads \
                 every row",
                kv.floor
            )
            .into());
        }
        let ctx_phys = kv.phys(ctx);
        let floor_phys = kv.phys_floor();
        let pos_blk = e.htod_i32(pos_block)?;
        let mut x = e.clone_dtod(noise_emb)?;
        for (li, l) in self.layers.iter().enumerate() {
            let mut xn = e.uninit(b * h)?;
            e.rms_norm(&x, &l.ln_in, &mut xn, h, b, c.eps)?;
            // DFlash2: dynamic conv wraps attention (see forward_block).
            let mut attn_dyn: Option<CudaSlice<f32>> = None;
            if let Some(d2) = &self.dflash2 {
                let (xc, dyn_) = self.d2_conv_prepare(e, &d2.attn_conv[li], &xn, b)?;
                xn = xc;
                attn_dyn = Some(dyn_);
            }
            let q0 = self.mm(e, &l.wq, &xn, b, h, nh * hd)?;
            let k0b = self.mm(e, &l.wk, &xn, b, h, nkv * hd)?;
            let v0b = self.mm(e, &l.wv, &xn, b, h, nkv * hd)?;
            let mut q = e.uninit(b * nh * hd)?;
            let mut kb = e.uninit(b * nkv * hd)?;
            e.rms_norm(&q0, &l.q_norm, &mut q, hd, b * nh, c.eps)?;
            e.rms_norm(&k0b, &l.k_norm, &mut kb, hd, b * nkv, c.eps)?;
            self.rope_rows(e, &mut q, &pos_blk, nh, b)?;
            self.rope_rows(e, &mut kb, &pos_blk, nkv, b)?;
            e.copy_into(&mut kv.k[li], ctx_phys * nkv * hd, &kb, b * nkv * hd)?;
            e.copy_into(&mut kv.v[li], ctx_phys * nkv * hd, &v0b, b * nkv * hd)?;
            let mut attn = e.uninit(b * nh * hd)?;
            let scale = 1.0f32 / (hd as f32).sqrt();
            if self.dflash2.is_some() && c.layer_sliding[li] {
                // Non-causal symmetric window (config is_causal=false): kv row index
                // == absolute position for BOTH ctx rows (committed order) and the
                // transient block rows, so the kernel's q_pos = (T_kv - T) + qt is the
                // absolute position and the old-side mask is exact. The future side
                // never binds (block <= window, asserted at load).
                d2_windowed_attn(
                    e,
                    &q,
                    &kv.k[li],
                    &kv.v[li],
                    &mut attn,
                    hd,
                    nh,
                    nkv,
                    b,
                    ctx_phys + b,
                    scale,
                    c,
                    floor_phys,
                )?;
            } else {
                e.sdpa_naive(
                    &q,
                    &kv.k[li],
                    &kv.v[li],
                    &mut attn,
                    hd,
                    nh,
                    nkv,
                    b,
                    ctx_phys + b,
                    scale,
                    false,
                )?;
            }
            let mut o = self.mm(e, &l.wo, &attn, b, nh * hd, h)?;
            if let (Some(d2), Some(dyn_)) = (&self.dflash2, &attn_dyn) {
                o = self.d2_conv_finish(e, &d2.attn_conv[li], &o, dyn_, b)?;
            }
            let mut x1 = e.uninit(b * h)?;
            e.add(&o, &x, &mut x1, b * h)?;
            let mut x1n = e.uninit(b * h)?;
            e.rms_norm(&x1, &l.ln_post, &mut x1n, h, b, c.eps)?;
            let mut mlp_dyn: Option<CudaSlice<f32>> = None;
            if let Some(d2) = &self.dflash2 {
                let (xc, dyn_) = self.d2_conv_prepare(e, &d2.mlp_conv[li], &x1n, b)?;
                x1n = xc;
                mlp_dyn = Some(dyn_);
            }
            let gate = self.mm(e, &l.w_gate, &x1n, b, h, c.n_ff)?;
            let up_ = self.mm(e, &l.w_up, &x1n, b, h, c.n_ff)?;
            let mut act = e.uninit(b * c.n_ff)?;
            e.silu_mul(&gate, &up_, &mut act, b * c.n_ff)?;
            let mut down = self.mm(e, &l.w_down, &act, b, c.n_ff, h)?;
            if let (Some(d2), Some(dyn_)) = (&self.dflash2, &mlp_dyn) {
                down = self.d2_conv_finish(e, &d2.mlp_conv[li], &down, dyn_, b)?;
            }
            let mut x2 = e.uninit(b * h)?;
            e.add(&down, &x1, &mut x2, b * h)?;
            x = x2;
        }
        let mut out = e.uninit(b * h)?;
        e.rms_norm(&x, &self.norm, &mut out, h, b, c.eps)?;
        Ok(out)
    }
}

/// Emit an accepted draft run under the `max_new` budget: check BEFORE each push — at
/// real acceptance the final round often accepts a draft at the boundary, and
/// push-then-check emitted max_new+1 tokens (plain emits exactly max_new; the E2E gate
/// read it as a length divergence at index max_new with the shared prefix
/// byte-identical). f8300340cd fixed generate_spec_dspark this way; generate_spec_dflash
/// kept the buggy shape until the hermes sweep (fixed 2026-08-23) — both now share this
/// one helper. Returns true when the caller must break (budget reached or EOS emitted).
fn emit_accepted_run(out: &mut Vec<u32>, accepted: &[u32], eos: &[u32], max_new: usize) -> bool {
    for &dt in accepted {
        if out.len() >= max_new {
            return true;
        }
        out.push(dt);
        if eos.contains(&dt) {
            return true;
        }
    }
    false
}

// ===== THE DRAFT-SOURCE SEAM (lane/glm5-extract2, phase 2 of the extraction program) ======
//
// `DraftSourcePlan` (memra-gguf `model_plan.rs`) has always been general: it is the PLAN's
// statement of where a family's drafts come from. What was glm5-named was everything on the
// ENGINE side of it — the loaded-drafter holder, the flag-to-drafter load contract, and the
// tap-layer resolution. All three are family-agnostic by content, so they live here, in the
// general DFlash module, and glm5 is a CONSUMER.
//
// WHAT IS DELIBERATELY *NOT* HERE, and why (phase-1 discipline, restated):
// the PER-SESSION draft state (`glm_spec::Glm5DraftState`) and the source-keyed round /
// maintenance walks. Those are not family-agnostic today: each arm reaches into the family's
// own cache planes (glm5's MLA latent plane, `HcTapSink` hc-contract taps, the KDA rollback
// stash) and the retained-q type carries the family's rank space. A trait over them would have
// exactly ONE implementor whose associated types are all glm5 types — a decorative trait cut
// blind, on the hottest file in the lane program. The trigger for that cut is the SECOND
// hybrid spec family's session state, which is what tells us which half of the state is
// shared. The trait sketch is banked in the lane doc so the second consumer starts from it,
// not from scratch.

/// A loaded alternate draft source: the drafter weights plus the byte identity they were
/// pinned by. Model-level (loaded ONCE per model, on the head engine where the trunk lm_head
/// it projects through lives — the MTP-head placement law); per-session state is the family's.
///
/// Generalized from `glm_spec::Glm5DflashDrafter`, which stays re-exported under its old name
/// for the glm5 call sites and gates.
pub struct DflashDrafter {
    pub draft: DflashDraft,
    /// First 8 hex of sha256(model.safetensors) — the boot-receipt identity pin
    /// (`b33c0347` for the probe-pinned incoai/GLM-5.3-Flash-DFlash2 @ dc77ff1c bytes).
    pub sha8: String,
}

/// Resolve a drafter's tap layers against the trunk it will read features from.
///
/// PURE (no env, no engine): the drafter's own `target_layer_ids`, plus a caller-supplied
/// `shift` and the trunk bound. `shift` exists because the tap-shift RED ARM is a GATE
/// INSTRUMENT owned by the family that runs the gate (`MEMRA_GLM5_*_GATE_RED` is classified
/// as an instrument, never a serving flag, and never generalized) — the family reads its own
/// red-arm env, prints its own tag, and passes the shift in here.
pub fn resolve_tap_layers(
    target_layer_ids: &[usize],
    n_trunk: usize,
    shift: usize,
    what: &str,
) -> Result<Vec<usize>, String> {
    if target_layer_ids.is_empty() {
        return Err(format!("{what} drafter config carries no target_layer_ids"));
    }
    let taps: Vec<usize> = target_layer_ids.iter().map(|t| t + shift).collect();
    if let Some(&bad) = taps.iter().find(|&&t| t >= n_trunk) {
        return Err(format!(
            "{what} tap layer {bad} is outside the {n_trunk}-layer trunk"
        ));
    }
    Ok(taps)
}

/// Load a DFlash2 drafter named by `flag` from `dir`, validating every contract that binds a
/// drafter to a TARGET — family-agnostic, because each one is a property of the pair, not of
/// the family:
///
/// * the checkpoint is a `DFlash2DraftModel` (the selector family is the only draft source
///   this seam serves);
/// * `cfg.hidden == n_embd` (the drafter consumes the target's features and projects through
///   the target's embed/lm_head);
/// * `cfg.target_layer_ids` name valid trunk layers;
/// * `cfg.mask_token_id` is inside the target vocab.
///
/// A set flag that cannot load is a LOUD failure, never a silent plain fallback. Every error
/// is prefixed `{flag}={dir}` so the operator sees the flag they typed; the glm5 call site's
/// message bytes are unchanged by construction.
pub fn load_drafter(
    e: &Engine,
    dir: &std::path::Path,
    flag: &str,
    n_trunk: usize,
    n_embd: usize,
    n_vocab: usize,
) -> Result<DflashDrafter, String> {
    let dpath = dir.display();
    let draft = DflashDraft::load(e, dir)
        .map_err(|err| format!("{flag}={dpath}: drafter load failed: {err}"))?;
    if draft.dflash2.is_none() {
        return Err(format!(
            "{flag}={dpath}: checkpoint is not a DFlash2DraftModel \
             (the glm5 draft source is the selector family only)"
        ));
    }
    if draft.cfg.hidden != n_embd {
        return Err(format!(
            "{flag}={dpath}: drafter hidden {} != target n_embd {n_embd} \
             (the drafter consumes target features and the target's embed/lm_head)",
            draft.cfg.hidden
        ));
    }
    if draft.cfg.target_layer_ids.is_empty()
        || draft.cfg.target_layer_ids.iter().any(|&t| t >= n_trunk)
    {
        return Err(format!(
            "{flag}={dpath}: target_layer_ids {:?} do not name valid \
             trunk layers (n_trunk {n_trunk})",
            draft.cfg.target_layer_ids
        ));
    }
    if draft.cfg.mask_token_id as usize >= n_vocab {
        return Err(format!(
            "{flag}={dpath}: mask token {} outside the target vocab {n_vocab}",
            draft.cfg.mask_token_id
        ));
    }
    let sha8 = crate::hybrid::sha256_file_hex8(&dir.join("model.safetensors"))
        .map_err(|err| format!("{flag}={dpath}: sha256 pin: {err}"))?;
    Ok(DflashDrafter { draft, sha8 })
}

#[cfg(test)]
mod draft_source_seam_tests {
    use super::resolve_tap_layers;

    #[test]
    fn taps_resolve_and_the_shift_is_the_callers() {
        assert_eq!(
            resolve_tap_layers(&[1, 12, 23], 46, 0, "glm5 DFlash2").unwrap(),
            vec![1, 12, 23]
        );
        // the red arm's +1 rides in as a parameter, not as an env read in here
        assert_eq!(
            resolve_tap_layers(&[1, 12, 23], 46, 1, "glm5 DFlash2").unwrap(),
            vec![2, 13, 24]
        );
    }

    #[test]
    fn empty_and_out_of_trunk_taps_refuse_by_name() {
        let err = resolve_tap_layers(&[], 46, 0, "glm5 DFlash2").unwrap_err();
        assert!(err.contains("no target_layer_ids"), "{err}");
        let err = resolve_tap_layers(&[1, 46], 46, 0, "glm5 DFlash2").unwrap_err();
        assert!(
            err.contains("tap layer 46 is outside the 46-layer trunk"),
            "{err}"
        );
        // the SHIFTED tap is what gets bounds-checked — the red arm must not be able to
        // walk off the trunk silently
        let err = resolve_tap_layers(&[45], 46, 1, "glm5 DFlash2").unwrap_err();
        assert!(err.contains("tap layer 46 is outside"), "{err}");
    }
}

#[cfg(test)]
mod emit_budget_tests {
    use super::emit_accepted_run;

    #[test]
    fn accepted_run_never_exceeds_max_new() {
        // TOOTH (hermes finding, fixed 2026-08-23): the dflash accept loop pushed THEN
        // checked, emitting max_new+1 whenever the final round accepted at the boundary.
        let mut out = vec![1, 2, 3]; // 3 committed, budget 4: exactly ONE slot left
        let stop = emit_accepted_run(&mut out, &[10, 11, 12], &[], 4);
        assert!(stop, "hitting the budget must break the round loop");
        assert_eq!(
            out,
            vec![1, 2, 3, 10],
            "exactly max_new tokens, never max_new+1"
        );
        // EOS inside the run stops after emitting it (unchanged semantics).
        let mut out = vec![1];
        let stop = emit_accepted_run(&mut out, &[10, 99, 12], &[99], 8);
        assert!(stop);
        assert_eq!(out, vec![1, 10, 99]);
        // A run fitting the budget with no EOS lets the round continue.
        let mut out = vec![1];
        assert!(!emit_accepted_run(&mut out, &[10, 11], &[], 8));
        assert_eq!(out, vec![1, 10, 11]);
    }
}

// ================= DFlash spec round (greedy, first light) =================
// Exact contract: identical output stream to plain greedy decode BY CONSTRUCTION — the
// target's batched verify argmax decides every committed token; the drafter only proposes.
// (Same verify+rewind pattern as generate_spec_gemma's eager round; t=16 verify rides the
// straddle-split-safe fa_decode_rows.)
impl crate::hybrid::HybridModel {
    pub fn generate_spec_dflash(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        prompt: &[u32],
        max_new: usize,
        eos: &[u32],
    ) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        let _numeric = self.enter_numeric();
        self.refuse_hyper("generate_spec_dflash")?;
        use crate::cache::{Cache, DflashTapSink};
        let n_embd = self.cfg.n_embd as usize;
        let c = &draft.cfg;
        assert!(
            draft.dflash2.is_none(),
            "DFlash2 drafters ride the qwen-hybrid dspark round (selector + windowed \
             attention); the gemma arm has no consumer for the family's ops"
        );
        assert_eq!(
            self.cfg.n_embd as usize, c.hidden,
            "draft hidden must match target n_embd"
        );
        let b = c.block_size;
        let n_taps = c.target_layer_ids.len();
        let max_ctx = prompt.len() + max_new + b + 8;
        // First light holds ctx <= sliding_window: the draft was trained with 4 sliding
        // layers (window 2048) and the first-light attention is windowless full — inside
        // the window the two are identical. The depth cell (1736 + 128) fits.
        assert!(
            max_ctx <= c.sliding_window,
            "first-light dflash round is windowless — ctx cap {} exceeds the draft window {}",
            max_ctx,
            c.sliding_window
        );
        let mut cache = Cache::new(e, &self.cfg, max_ctx)?;

        // ---- prime with taps armed ----
        let tp = prompt.len();
        cache.dflash_taps = Some(DflashTapSink {
            layer_ids: c.target_layer_ids.clone(),
            buf: e.uninit(tp * n_taps * n_embd)?,
            hidden: n_embd,
            t: tp,
            base: 0,
            origin: 0,
        });
        let t_prime = std::time::Instant::now();
        let (logits, _h_seed, _hiddens) = self.prime_cache(e, prompt, &mut cache, 0)?;
        let mut last = crate::forward::argmax(&logits) as u32;
        // draft KV cache: ingest the prompt's ctx features once; per round only the kept
        // rows ingest + the block projects (round cost O(block), not O(ctx)).
        let mut dkv = DflashKv::new(e, &draft.cfg, max_ctx)?;
        {
            // CHUNKED ingest (depth OOM fix): the 1736-row prompt tap buffer is ~224MB f32;
            // running fc + 5-layer k/v projection over it in one shot stacks another
            // ~300MB of transients on the ~21.3GB trunk peak. 256-row windows bound the
            // transient set; identical values (row-independent ops).
            let taps = cache.dflash_taps.take().unwrap();
            let n_taps_h = n_taps * n_embd;
            let mut r0 = 0usize;
            while r0 < tp {
                let t_c = (tp - r0).min(256);
                let tv = e.view(&taps.buf, tp * n_taps_h);
                let win = tv.slice(r0 * n_taps_h..(r0 + t_c) * n_taps_h);
                let mut chunk = e.uninit(t_c * n_taps_h)?;
                e.copy_view_into(&mut chunk, 0, &win, t_c * n_taps_h)?;
                let f = draft.ctx_features(e, &chunk, t_c)?;
                let pos_c: Vec<i32> = ((r0 as i32)..(r0 + t_c) as i32).collect();
                draft.ingest_ctx(e, &mut dkv, &f, &pos_c, t_c)?;
                r0 += t_c;
            }
        }
        let mut ctx_len = tp;
        e.stream().synchronize()?;
        // published prime wall (the run-spec/gemma-gate timing contract subtracts it)
        crate::PRIME_NANOS.store(
            t_prime.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );

        // embed-scale seam (MEMRA_DFLASH_EMB_SCALE): gemma trunks scale embeddings by
        // sqrt(n_embd) INSIDE the forward; whether the z-lab gemma4 training fed the
        // drafter scaled or raw embed rows is not visible from the reference (qwen path
        // uses raw embed_tokens). Acceptance arbitrates; default raw.
        let emb_scale = if std::env::var("MEMRA_DFLASH_EMB_SCALE").as_deref() == Ok("1") {
            (n_embd as f32).sqrt()
        } else {
            1.0
        };

        let mut out = Vec::with_capacity(max_new);
        let n_vocab = self.output.out_features();
        // VERIFY WIDTH (MEMRA_DFLASH_VERIFY_T, default 8): the drafter always drafts a full
        // block (its trained mask pattern) but only the first vt rows go through the target
        // verify — the t=16 verify rides the untuned b16 tier at ~32% of the byte wall
        // (65ms/verify) while b8 rides the tuned r2 tier; with ~2.7 committed/round the
        // deep block positions almost never survive anyway. Exactness unaffected (verify
        // still decides every committed token).
        let vt_cap: usize = std::env::var("MEMRA_DFLASH_VERIFY_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
            .clamp(2, b);
        // adaptive verify width (MEMRA_DFLASH_ADAPT!=0, MTP accepted+1 recipe): next round
        // verifies one past this round's accepted run (`ladder_vt`, clamped [min(3, cap), cap]).
        let adapt = std::env::var("MEMRA_DFLASH_ADAPT").as_deref() != Ok("0");
        let mut vt = vt_cap;
        let mut attempted = 0usize;
        let mut accepted = 0usize;
        // The whole round runs in the decode-exact matmul scope: the m=16 draft mms were
        // otherwise falling into the prefill-GEMM class (770us/matmul, 17% of the depth
        // round). Prime (before this loop) keeps the prefill GEMM path. RAII: a `?` exit
        // anywhere in the loop restores the pre-scope value instead of latching exact ON
        // engine-wide (hermes finding, fixed 2026-08-23).
        let exact_scope = e.exact_scope(true);
        'outer: while out.len() < max_new {
            let start = cache.pos; // committed length
            // ---- draft: block = [last, MASK x b-1] ----
            let mut block: Vec<u32> = vec![c.mask_token_id; b];
            block[0] = last;
            let mut noise = e.htod(&self.embd.try_gather(n_embd, &block)?)?;
            if emb_scale != 1.0 {
                e.scale_inplace(&mut noise, emb_scale, b * n_embd)?;
            }
            if std::env::var("MEMRA_DFLASH_DEBUG").as_deref() == Ok("1") && start == cache.pos {
                let nv = e.dtoh(&noise)?;
                let r0: f32 = nv[..n_embd].iter().map(|x| x * x).sum::<f32>().sqrt();
                let r1: f32 = nv[n_embd..2 * n_embd]
                    .iter()
                    .map(|x| x * x)
                    .sum::<f32>()
                    .sqrt();
                eprintln!(
                    "[dflash noise] |row0(last)|={r0:.3} |row1(MASK id {})|={r1:.3}",
                    c.mask_token_id
                );
            }
            let pos_block: Vec<i32> = ((start as i32)..(start + b) as i32).collect();
            let dh = draft.forward_round(e, &mut dkv, &noise, &pos_block)?;
            // draft tokens = argmax(lm_head(h rows 1..b))
            let mut rows = e.uninit((b - 1) * n_embd)?;
            {
                let dv = e.view(&dh, b * n_embd);
                let tail = dv.slice(n_embd..b * n_embd);
                e.copy_view_into(&mut rows, 0, &tail, (b - 1) * n_embd)?;
            }
            let mut dl = e.matmul(&self.output, &rows, b - 1)?;
            // SEMI-AR MARKOV CHAIN (DSpark head, when present):
            // left-to-right, logits_k += W2(W1[prev realized token]) — the whole chain
            // stays on-device (chain_d[0] = the pending token; argmax k writes
            // chain_d[k+1], the k+1 bias gathers from it). Greedy mirror of the patch's
            // _markov_semiar_sample_block.
            let mut chain_d = e.stream().alloc_zeros::<u32>(b)?;
            if let Some(mk) = &draft.markov {
                e.set_u32_one(&mut chain_d, last)?;
                for k in 0..(b - 1) {
                    let mut f = e.uninit(mk.rank)?;
                    e.gather_row_bf16(&mk.w1_bf16, &chain_d, k, &mut f, mk.rank)?;
                    let bias = e.matmul(&mk.w2, &f, 1)?;
                    e.add_row_inplace(&mut dl, &bias, n_vocab, k * n_vocab)?;
                    e.argmax_token_device_col(&dl, k, n_vocab, &mut chain_d, k + 1)?;
                }
            } else {
                for i in 0..(b - 1) {
                    e.argmax_token_device_col(&dl, i, n_vocab, &mut chain_d, i + 1)?;
                }
            }
            let chain = e.dtoh_u32(&chain_d)?;
            let dtoks = &chain[1..];
            for (i, &dt) in dtoks.iter().enumerate() {
                block[i + 1] = dt;
            }
            let dbg = std::env::var("MEMRA_DFLASH_DEBUG").as_deref() == Ok("1");

            // ---- verify: one t=vt target forward with taps armed ----
            let vblock = &block[..vt];
            cache.dflash_taps = Some(DflashTapSink {
                layer_ids: c.target_layer_ids.clone(),
                buf: e.uninit(vt * n_taps * n_embd)?,
                hidden: n_embd,
                t: vt,
                base: 0,
                origin: 0,
            });
            let (vam, _vh) = self.gemma4_decode_step_t_am(e, vblock, start, &mut cache)?;
            let taps = cache.dflash_taps.take().unwrap();
            if dbg {
                eprintln!(
                    "[dflash r] start={start} last={last}\n  draft={:?}\n  vam  ={:?}",
                    &block[1..],
                    vam
                );
            }

            // ---- accept ----
            let mut m = 0usize;
            while m < vt - 1 && block[m + 1] as usize == vam[m] as usize {
                m += 1;
            }
            crate::check_tokens(&vam[..=m], n_vocab)?;
            attempted += vt - 1;
            accepted += m;
            out.push(last);
            if eos.contains(&last) {
                break 'outer;
            }
            if emit_accepted_run(&mut out, &block[1..=m], eos, max_new) {
                break 'outer;
            }
            let next = vam[m];

            // ---- commit/rollback: keep m+1 of the b appended rows ----
            let keep = m + 1;
            for kvl in cache.kv.iter_mut().flatten() {
                kvl.len -= vt - keep;
                e.set_i32_one(&mut kvl.len_d, kvl.len as i32)?;
            }
            cache.pos -= vt - keep;

            // ---- ingest the kept rows' ctx features into the draft KV ----
            {
                let tv = e.view(&taps.buf, vt * n_taps * n_embd);
                let keep_view = tv.slice(0..keep * n_taps * n_embd);
                let mut kept = e.uninit(keep * n_taps * n_embd)?;
                e.copy_view_into(&mut kept, 0, &keep_view, keep * n_taps * n_embd)?;
                let f = draft.ctx_features(e, &kept, keep)?;
                let pos_k: Vec<i32> = ((ctx_len as i32)..(ctx_len + keep) as i32).collect();
                draft.ingest_ctx(e, &mut dkv, &f, &pos_k, keep)?;
                ctx_len += keep;
            }
            last = next;
            if adapt {
                vt = ladder_vt(m, vt_cap);
            }
        }
        drop(exact_scope);
        if std::env::var("MEMRA_SPEC_STATS").as_deref() == Ok("1") {
            eprintln!(
                "[dflash] acceptance {accepted}/{attempted} = {:.3}",
                accepted as f64 / attempted.max(1) as f64
            );
        }
        Ok(out)
    }
}

// ================= Engine-bundle slice 1: batched GDN state snapshot ====================
// DSF-ROUNDCOST-20260820 §1.1 measured the dspark round's `cache.snapshot(e)` at 0.67 ms
// native wall — 48 linear layers x {conv, ssm} x (alloc_zeros + memcpy_dtod) of pure
// dispatch serialization, zero kernels. This batcher holds ONE persistent CacheSnapshot
// (buffers allocated on round 1, reused every round — kills the per-round alloc/memset
// churn) plus device pointer tables, so a round's snap is one small H2D table refresh
// (the ssm handles ping-pong per verify row, so live pointers are re-read each round;
// conv handles are rolled in place and never move) + TWO `copy_batch_uniform_f32`
// launches. Bytes, buffers and stream order are identical to `Cache::snapshot`; only the
// dispatch count changes, so acceptance and streams stay bit-identical (E2E-gated).

pub(crate) struct DsparkSnapBatch {
    pub(crate) snap: crate::cache::CacheSnapshot,
    /// Linear-attention layer indices, in `conv_table`/`ssm_table` order.
    lin: Vec<usize>,
    /// [src_0..src_{n-1}, dst_0..dst_{n-1}] — live conv states -> snapshot conv buffers.
    conv_table: CudaSlice<u64>,
    ssm_table: CudaSlice<u64>,
    host_ssm: Vec<u64>,
    conv_words: usize,
    ssm_words: usize,
}

impl DsparkSnapBatch {
    /// Build from a fresh full snapshot (this IS round 1's snap — the caller uses
    /// `self.snap` directly after `new`). Returns None when the cache has no linear
    /// layers or their state sizes are non-uniform (a future hybrid shape) — the caller
    /// then stays on the legacy per-layer snapshot rather than copying wrong byte counts.
    pub(crate) fn new(
        e: &Engine,
        cache: &crate::cache::Cache,
    ) -> Result<Option<Self>, Box<dyn std::error::Error>> {
        use cudarc::driver::DevicePtr;
        let snap = cache.snapshot(e)?;
        let lin: Vec<usize> = (0..cache.recur.len())
            .filter(|&il| cache.recur[il].is_some())
            .collect();
        if lin.is_empty() {
            return Ok(None);
        }
        let first = cache.recur[lin[0]].as_ref().unwrap();
        let (conv_words, ssm_words) = (first.conv_state.len(), first.ssm_state.len());
        for &il in &lin {
            let rl = cache.recur[il].as_ref().unwrap();
            if rl.conv_state.len() != conv_words || rl.ssm_state.len() != ssm_words {
                return Ok(None);
            }
        }
        let n = lin.len();
        let mut host_conv = vec![0u64; 2 * n];
        let mut host_ssm = vec![0u64; 2 * n];
        {
            let s = &e.gpu.stream();
            for (k, &il) in lin.iter().enumerate() {
                let rl = cache.recur[il].as_ref().unwrap();
                let (pc, _g0) = rl.conv_state.device_ptr(s);
                let (ps, _g1) = rl.ssm_state.device_ptr(s);
                let (dc, _g2) = snap.conv[il].as_ref().unwrap().device_ptr(s);
                let (ds, _g3) = snap.ssm[il].as_ref().unwrap().device_ptr(s);
                host_conv[k] = pc;
                host_conv[n + k] = dc;
                host_ssm[k] = ps;
                host_ssm[n + k] = ds;
            }
        }
        let conv_table = e.htod_u64(&host_conv)?;
        let ssm_table = e.htod_u64(&host_ssm)?;
        Ok(Some(Self {
            snap,
            lin,
            conv_table,
            ssm_table,
            host_ssm,
            conv_words,
            ssm_words,
        }))
    }

    /// The per-round snap: refresh kv lens/pos host-side (as `snapshot_into` does),
    /// re-read the live ssm handles into the table (gdn ping-pong moves them; the conv
    /// handles and every snapshot dst are stable), then two batched-copy launches.
    pub(crate) fn refresh(
        &mut self,
        e: &Engine,
        cache: &crate::cache::Cache,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use cudarc::driver::DevicePtr;
        for il in 0..cache.kv.len() {
            self.snap.kv_len[il] = cache.kv[il].as_ref().map(|kvl| kvl.len);
        }
        self.snap.pos = cache.pos;
        let n = self.lin.len();
        {
            let s = &e.gpu.stream();
            for (k, &il) in self.lin.iter().enumerate() {
                let rl = cache.recur[il].as_ref().unwrap();
                let (ps, _g) = rl.ssm_state.device_ptr(s);
                self.host_ssm[k] = ps;
            }
        }
        e.htod_u64_into(&self.host_ssm, &mut self.ssm_table)?;
        e.copy_batch_uniform_f32(&self.conv_table, n, self.conv_words)?;
        e.copy_batch_uniform_f32(&self.ssm_table, n, self.ssm_words)?;
        Ok(())
    }
}

// ================= DSpark spec round, QWEN-HYBRID target (lane/dspark-q38-recover) =====
// The q38 twin of generate_spec_dflash. Same drafter machinery (rounds, markov chain,
// draft KV, adaptive verify width); the TARGET side swaps gemma4's dense verify for the
// qwen serving-class verify funnel (dspark_verify_t_am) + snapshot/rollback, because the
// hybrid GDN conv/ssm state mutates in place — dense KV truncation cannot roll it back.
// Exactness contract unchanged: identical stream to plain greedy BY CONSTRUCTION (the
// target's verify argmax decides every committed token).
impl crate::hybrid::HybridModel {
    #[allow(clippy::type_complexity)] // allow: one-shot composite type; naming it would hide the shape that matters at the call site
    pub fn generate_spec_dspark(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        prompt: &[u32],
        max_new: usize,
        eos: &[u32],
        sampling: Option<&crate::spec::SpecSampling>,
    ) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        let _numeric = self.enter_numeric();
        self.refuse_hyper("generate_spec_dspark")?;
        use crate::cache::{Cache, DflashTapSink};
        assert!(
            !self.uses_gemma_program(),
            "gemma4 targets use generate_spec_dflash; this is the qwen-hybrid arm"
        );
        // SAMPLED ADMISSION (T>0, lane/dspark-sampled-admission-20260820): Some+temp>0
        // routes the round's proposal/accept through the rejection-sampling arms; None or
        // temp==0 keeps every greedy path byte-identical (the exactness instrument).
        let sp_on: Option<&crate::spec::SpecSampling> = sampling.filter(|s| s.temp > 0.0);
        // GREEDY + PENALTIES (lane/dspark-greedy-penalised, 2026-09-07): the bin arm of the
        // served one. Before this lane a temp==0 config carrying non-identity penalties was a
        // loud refusal here (the greedy walk argmaxed RAW verify columns); it now verifies by
        // penalised argmax, the same program the plain host sampler runs token by token.
        let sp_gp: Option<&crate::spec::SpecSampling> = sampling.filter(|s| s.greedy_penalized());
        let pen_on = sp_on.is_some_and(|s| s.pen_on()) || sp_gp.is_some();
        let mut pen_hist: Vec<u32> = match sampling.filter(|s| s.pen_on()) {
            Some(sp) => crate::spec::pen_window_seed(&[], prompt, sp.penalty_last_n),
            None => Vec::new(),
        };
        let (mut sctr, mut uctr) = (0u32, 0u32);
        let n_embd = self.cfg.n_embd as usize;
        let c = &draft.cfg;
        assert_eq!(
            self.cfg.n_embd as usize, c.hidden,
            "draft hidden must match target n_embd"
        );
        let b = c.block_size;
        let n_taps = c.target_layer_ids.len();
        let max_ctx = prompt.len() + max_new + b + 8;
        // DFlash2 implements the reference's non-causal symmetric sliding window in
        // the round attention (sdpa_naive_w), so depth past the window is admitted;
        // other families keep the historical windowless contract.
        assert!(
            draft.dflash2.is_some() || max_ctx <= c.sliding_window,
            "dspark round is windowless — ctx cap {} exceeds the draft window {}",
            max_ctx,
            c.sliding_window
        );
        let mut cache = Cache::new(e, &self.cfg, max_ctx)?;

        // ---- prime with taps armed: the serving walker (memra#365, lane/spill-c day 20) ----
        // One trunk-chunk sink plus the 256-row carry, every chunk's tap rows ingested before
        // the next chunk is primed (`prime_dflash_taps`, the path #370 bounded for serving).
        // The former whole-prompt sink (`tp x n_taps x n_embd` f32: 13,421,568,000 bytes at
        // 131,070 tokens on the 27B) and the monolithic prime's `tp x n_embd` hiddens are gone.
        // Same chunk grid (one `prime_cache` call per `prime_chunk_ranges` range, each a
        // single internal chunk with the request-absolute `seq_end`), same 256-row ingest
        // partition at the same absolute positions: the tap values, the draft KV and the
        // stream are bit-identical to the whole-buffer path. No split, no boundary capture
        // (standalone), GDN chunking untouched.
        let tp = prompt.len();
        let t_prime = std::time::Instant::now();
        let mut dkv = DflashKv::new(e, &draft.cfg, max_ctx)?;
        let mut oracle = crate::alloc_trace_on().then(DflashPrimeOracle::default);
        let mut boundary: Option<crate::spec::SpecBoundaryCapture> = None;
        let logits = self.prime_dflash_taps(
            e,
            draft,
            &mut cache,
            &mut dkv,
            prompt,
            None,
            &mut boundary,
            oracle.as_mut(),
        )?;
        if let Some(oracle) = oracle {
            oracle.finish(e, tp, &logits, None)?;
        }
        // Boundary token: greedy takes the argmax (byte contract); sampled draws it from
        // the request's own filtered target through the session Philox stream — the same
        // shipped composition the frspec route uses (sample_check arm 9 oracles it).
        let mut last = match sp_on {
            Some(sp) => crate::spec::sample_boundary_token(
                e,
                &logits,
                sp,
                &pen_hist,
                &mut sctr,
                "dspark-prime",
            )?,
            None => crate::forward::argmax(&logits) as u32,
        };
        let mut ctx_len = tp;
        e.stream().synchronize()?;
        crate::PRIME_NANOS.store(
            t_prime.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );

        let mut out = Vec::with_capacity(max_new);
        let n_vocab = self.output.out_features();
        // Harvest convention (DSPARK-POSTMORTEM-20260820.md): which drafter output rows
        // become draft candidates. nd = drafts/round; verify carries [anchor, drafts]
        // = up to nd+1 rows. FAMILY-keyed for DFlash2 (mask-fill by construction),
        // else default = the CHECKPOINT's own strategy census (owner-ratified flip,
        // 2026-08-20); explicit env still wins (contradiction refuses).
        let harvest = DsparkHarvest::for_draft(draft);
        let nd = harvest.n_drafts(b);
        let r0 = harvest.first_row();
        let vt_cap: usize = std::env::var("MEMRA_DFLASH_VERIFY_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(nd + 1)
            .clamp(2, nd + 1);
        let adapt = std::env::var("MEMRA_DFLASH_ADAPT").as_deref() != Ok("0");
        // Verify-window policy: confidence-slot tau=.5 on checkpoints carrying an
        // accept-rate head (H4 default); confidence cumprod tau=.25 using DFlash2's
        // candidate-selector probabilities on head-less DFlash2 checkpoints; reactive
        // ladder when neither signal exists or MEMRA_DFLASH_ADAPT=0.
        let vt_policy = DsparkVtPolicy::resolve_for_profile(
            draft.confidence.is_some(),
            draft.dflash2.is_some(),
            e.hardware_profile().engine.dflash2_verify_window,
        );
        let head_confidence = vt_policy.is_confidence() && draft.confidence.is_some();
        let selector_confidence =
            vt_policy.is_confidence() && draft.confidence.is_none() && draft.dflash2.is_some();
        if vt_policy.is_confidence() {
            assert!(
                draft.confidence.is_some() || draft.dflash2.is_some(),
                "MEMRA_DSPARK_VT={vt_policy:?} needs a checkpoint with an accept-rate \
                 head or a DFlash2 candidate selector"
            );
        }
        let mut vt = vt_cap;
        let mut attempted = 0usize;
        let mut accepted = 0usize;
        // Engine-bundle slice 1: persistent batched snapshot (None until round 1; stays
        // None — legacy per-layer snapshot — when the batcher declines the cache shape).
        let mut snapb: Option<DsparkSnapBatch> = None;
        let mut snapb_off = false;
        // Engine-bundle slice 2: deferred chain readback needs the resident embed table
        // (verify then embeds chain_d directly). Only external confidence-head policies
        // read back hidden rows pre-verify; DFlash2 selector-q already syncs at the walk.
        let defer_rb = !head_confidence;
        let (embd_qt, embd_rb) = self.embd.qt_and_row_bytes(n_embd);
        let embd_gpu = if !defer_rb || crate::spec::spec_host_embd() {
            None
        } else {
            Some(
                self.embd_gpu
                    .get_or_init(|| e.upload_u8(&self.embd.raw).expect("embed table upload")),
            )
        };
        // Engine-bundle slice 3: per-(segment, vt) verify graphs for the linear-layer runs
        // (rides the slice-2 deferred path only — device tokens keep the whole verify off
        // the host). PERSISTENT across generations on the model (rebuilding per call
        // re-captured ~80 graphs per prompt — measured 97.8 -> 79.1 tok/s e2e); the
        // captured bodies are cache-independent: all state reads go through per-round
        // refreshed pointer tables and ctx-owned slabs. None = eager walk, byte-identical.
        let mut vg_guard = self.dspark_vgraphs.lock().unwrap();
        if vg_guard.is_none() && embd_gpu.is_some() && crate::spec::dspark_verify_graph_on() {
            *vg_guard = crate::spec::DsparkVerifyGraphs::new(e, &cache, vt_cap, n_embd)?;
        }
        let vgraphs: &mut Option<crate::spec::DsparkVerifyGraphs> = &mut vg_guard;
        // per-phase economics counters (ns) — the verify-toll dataset
        let (mut ns_draft, mut ns_snap, mut ns_verify, mut ns_roll, mut ns_ingest) =
            (0u64, 0u64, 0u64, 0u64, 0u64);
        let mut rounds = 0usize;
        let stats = std::env::var("MEMRA_SPEC_STATS").as_deref() == Ok("1");
        let clock = |on: bool, e: &Engine| -> std::time::Instant {
            if on {
                let _ = e.stream().synchronize();
            }
            std::time::Instant::now()
        };
        'outer: while out.len() < max_new {
            rounds += 1;
            let start = cache.pos; // committed length
            // ---- draft: block = [last, MASK x b-1] (decode-exact class for the m=b mms) ----
            let t0 = clock(stats, e);
            // RAII: a `?` exit restores the pre-scope value instead of latching exact
            // ON engine-wide (hermes finding, fixed 2026-08-23).
            let exact_scope = e.exact_scope(true);
            let mut block: Vec<u32> = vec![c.mask_token_id; b];
            block[0] = last;
            let noise = e.htod(&self.embd.try_gather(n_embd, &block)?)?;
            let pos_block: Vec<i32> = ((start as i32)..(start + b) as i32).collect();
            let dh = draft.forward_round(e, &mut dkv, &noise, &pos_block)?;
            // Harvest: logits over rows r0..r0+nd (Dflash: mask rows 1..b-1, fill
            // semantics; Dspark: ALL b rows, shifted semantics — row k predicts
            // anchor+k+1, so col k of `dl` is the draft for position start+k+1).
            let mut rows = e.uninit(nd * n_embd)?;
            {
                let dv = e.view(&dh, b * n_embd);
                let src = dv.slice(r0 * n_embd..(r0 + nd) * n_embd);
                e.copy_view_into(&mut rows, 0, &src, nd * n_embd)?;
            }
            // TRIMMED DRAFT HEAD (lane/dflash2-head-trim, 2026-08-25): DFlash2 family
            // only — the selector consumes (value, candidate-id) pairs, so a d2t remap
            // after top-k restores true ids; the markov/chain arms argmax dl columns
            // into token ids DIRECTLY and must keep the full head. Reuses the FR-Spec
            // self-trim the load path builds on the MTP struct (MEMRA_FRSPEC_TRIM):
            // gathered rows of the target's own head, zero requant. Verify stays
            // full-vocab, so the trim moves draft acceptance only, never output.
            let trim = if draft.dflash2.is_some() {
                self.mtp
                    .as_ref()
                    .filter(|m| m.d2t_from_target_head)
                    .and_then(|m| m.shared_head_head.as_ref().zip(m.d2t.as_ref()))
                    // MEMRA_MTP_SKIP stub: the same target-head trimmed rows, parked in
                    // `dflash_trim` because the embedded MTP block was skipped (hybrid.rs;
                    // rows are target-head by construction; the loader refuses otherwise).
                    .or_else(|| self.dflash_trim.as_ref().map(|t| (&t.head, &t.d2t)))
                    .filter(|(_, d2t)| !d2t.is_empty())
            } else {
                None
            };
            let (dl_head, dl_vocab) = match trim {
                Some((head, d2t)) => (head, d2t.len()),
                None => (&self.output, n_vocab),
            };
            let trim_d2t = trim.map(|(_, d2t)| d2t.as_slice());
            let mut dl = e.matmul(dl_head, &rows, nd)?;
            // Family/sampling-keyed proposal (v0.100 train merge of the port and H4/
            // engine-bundle stacks — BOTH programs preserved):
            //  - SAMPLED (sp_on): rejection-sampling proposal, records the true per-slot
            //    q (family-keyed inside: selector for DFlash2, markov-corrected rows
            //    otherwise). Host CDF/readback syncs inside — slice-2 deferral N/A.
            //  - DFlash2 greedy: the candidate path selector REPLACES the markov chain
            //    (reference DFlash2DraftModel.propose — greedy arm).
            //  - markov/plain greedy chain: the engine-bundle arm; slice-2 readback
            //    deferral decided below (needs the ckpt arm reads).
            // Confidence policy: stash each slot's markov prev-token embedding (the
            // exact `w1` row the chain gathers) into a [nd, rank] buffer — d2d async,
            // read back beside `rows` in one host sync after the chain.
            let want_conf_emb =
                head_confidence && draft.confidence.as_ref().is_some_and(|ch| ch.with_markov);
            let mut conf_emb: Option<CudaSlice<f32>> = match (&draft.markov, want_conf_emb) {
                (Some(mk), true) => Some(e.uninit(nd * mk.rank)?),
                (None, true) => unreachable!(
                    "with_markov confidence head without a markov table — the loader forbids it"
                ),
                _ => None,
            };
            let mut cand: Vec<u32> = Vec::with_capacity(nd + 1);
            let mut prop: Option<DsparkDraftSample> = None;
            let mut chain_dev: Option<CudaSlice<u32>> = None;
            let mut selector_probs: Option<Vec<f32>> = None;
            if let Some(sp) = sp_on {
                let (tail, ds) = draft.dspark_propose_sampled(
                    e,
                    &mut dl,
                    &rows,
                    nd,
                    dl_vocab,
                    last,
                    sp,
                    &mut sctr,
                    &mut uctr,
                    conf_emb.as_mut(),
                    trim_d2t,
                )?;
                drop(exact_scope);
                cand.push(last);
                cand.extend_from_slice(&tail);
                if selector_confidence
                    && let DsparkDraftSample::Selector {
                        ref q_rows, top_k, ..
                    } = ds
                {
                    selector_probs = Some(dflash2_sampled_max_probs(q_rows, nd, top_k));
                }
                prop = Some(ds);
            } else if draft.dflash2.is_some() {
                let (path, q_chosen) =
                    draft.dflash2_propose_greedy_q(e, &dl, &rows, nd, dl_vocab, last, trim_d2t)?;
                drop(exact_scope);
                cand.push(last);
                cand.extend_from_slice(&path);
                if selector_confidence {
                    selector_probs = Some(q_chosen);
                }
            } else {
                let mut chain_d = e.stream().alloc_zeros::<u32>(nd + 1)?;
                if let Some(mk) = &draft.markov {
                    e.set_u32_one(&mut chain_d, last)?;
                    for k in 0..nd {
                        let mut f = e.uninit(mk.rank)?;
                        e.gather_row_bf16(&mk.w1_bf16, &chain_d, k, &mut f, mk.rank)?;
                        if let Some(ce) = conf_emb.as_mut() {
                            let fv = e.view(&f, mk.rank);
                            e.copy_view_into(ce, k * mk.rank, &fv, mk.rank)?;
                        }
                        let bias = e.matmul(&mk.w2, &f, 1)?;
                        e.add_row_inplace(&mut dl, &bias, n_vocab, k * n_vocab)?;
                        e.argmax_token_device_col(&dl, k, n_vocab, &mut chain_d, k + 1)?;
                    }
                } else {
                    if want_conf_emb {
                        // chain_d[0] must carry the anchor — slot 0's prev token.
                        e.set_u32_one(&mut chain_d, last)?;
                    }
                    for i in 0..nd {
                        if let (Some(ce), Some(mk)) = (conf_emb.as_mut(), &draft.markov) {
                            let mut f = e.uninit(mk.rank)?;
                            e.gather_row_bf16(&mk.w1_bf16, &chain_d, i, &mut f, mk.rank)?;
                            let fv = e.view(&f, mk.rank);
                            e.copy_view_into(ce, i * mk.rank, &fv, mk.rank)?;
                        }
                        e.argmax_token_device_col(&dl, i, n_vocab, &mut chain_d, i + 1)?;
                    }
                }
                drop(exact_scope);
                chain_dev = Some(chain_d);
            }
            // MEMRA_DSPARK_CKPT (default 1): verify with the MTP column-stash armed so a
            // partial accept restores state directly. =0 keeps the snapshot+replay arm
            // (the oracle the stash arm is gated against — MEMRA_DSPARK_CKPT_GATE=1 runs
            // BOTH per partial round and byte-compares the resulting cache state).
            // Read here (was at the verify site) — slice 2's deferral needs the arm
            // choice before deciding whether the chain readback can move past verify.
            let ckpt_on = std::env::var("MEMRA_DSPARK_CKPT").as_deref() != Ok("0");
            let ckpt_gate = std::env::var("MEMRA_DSPARK_CKPT_GATE").as_deref() == Ok("1");
            // SAMPLED x ckpt-gate refusal: the gate compares verify argmaxes across a
            // replay — a greedy-exactness instrument (port lane). Refuse loudly.
            if sp_on.is_some() && ckpt_gate {
                return Err(
                    "MEMRA_DSPARK_CKPT_GATE compares verify argmaxes across a replay \
                            — a greedy-exactness instrument; unset it for T>0 dspark rounds"
                        .into(),
                );
            }
            // Slice 2: under the stash/gate arms with a resident embed table, the GREEDY
            // chain readback is DEFERRED past verify dispatch and merged with the argmax
            // readback into one sync. The replay arm (CKPT=0) verifies host tokens and
            // keeps the legacy order; the sampled and DFlash2 proposals already synced
            // at the walk (chain_dev is None there).
            let deferred = chain_dev.is_some()
                && embd_gpu.is_some()
                && (ckpt_on || ckpt_gate)
                && sp_gp.is_none();
            // ---- confidence window: size THIS round's verify from head or selector-q ----
            if head_confidence {
                let ch = draft.confidence.as_ref().expect("asserted at loop entry");
                let (rows_h, emb_h) = match conf_emb.as_ref() {
                    Some(ce) => {
                        let (a, b2) = e.dtoh_pair(&rows, ce)?;
                        (a, Some(b2))
                    }
                    None => (e.dtoh(&rows)?, None),
                };
                let rank = draft.markov.as_ref().map(|m| m.rank).unwrap_or(0);
                let mut raws = Vec::with_capacity(nd);
                for k in 0..nd {
                    let hrow = &rows_h[k * n_embd..(k + 1) * n_embd];
                    let emb = emb_h.as_ref().map(|eh| &eh[k * rank..(k + 1) * rank]);
                    raws.push(ch.raw_score(hrow, emb));
                }
                vt = vt_policy
                    .size_window(&raws, vt_cap)
                    .expect("confidence policies always size the window");
            } else if let Some(probs) = selector_probs.as_deref() {
                vt = vt_policy
                    .size_window_probs(probs, vt_cap)
                    .expect("confidence policies always size the window");
            }
            // Verify candidates: [anchor, draft 1..nd]. Under Dflash this is the
            // historical `block` content; under Dspark it is one longer than the
            // drafter's input block (nd = b drafts + the anchor). The sampled/DFlash2
            // proposals built `cand` at the walk; deferred greedy rounds build it after
            // the merged readback — the bytes are identical (chain_d is written before
            // either sync).
            if let Some(chain_d) = chain_dev.as_ref()
                && !deferred
            {
                let chain = e.dtoh_u32(chain_d)?;
                cand.push(last);
                cand.extend_from_slice(&chain[1..]);
            }
            ns_draft += clock(stats, e).duration_since(t0).as_nanos() as u64;

            // ---- snapshot (GDN conv/ssm state + KV lens), then verify t=vt ----
            let t1 = std::time::Instant::now();
            // Slice 1: batched snap (one table refresh + two copy launches) with the
            // legacy per-layer snapshot as the kill-switch / non-uniform fallback.
            let mut snap_legacy: Option<crate::cache::CacheSnapshot> = None;
            if !snapb_off && snapb.is_none() {
                snapb = DsparkSnapBatch::new(e, &cache)?;
                snapb_off = snapb.is_none();
            } else if let Some(sb) = snapb.as_mut() {
                sb.refresh(e, &cache)?;
            }
            let snap: &crate::cache::CacheSnapshot = match snapb.as_ref() {
                Some(sb) => &sb.snap,
                None => {
                    snap_legacy = Some(cache.snapshot(e)?);
                    snap_legacy.as_ref().unwrap()
                }
            };
            let _ = &snap_legacy;
            ns_snap += clock(stats, e).duration_since(t1).as_nanos() as u64;
            let t2 = std::time::Instant::now();
            // Slice 3: the tap-sink buffer is persistent per vt in the graphs ctx
            // (captured segments bake its address); fully rewritten by every verify.
            let tap_buf = match vgraphs.as_mut().and_then(|g| g.tap_bufs.remove(&vt)) {
                Some(buf) => buf,
                None => e.uninit(vt * n_taps * n_embd)?,
            };
            cache.dflash_taps = Some(DflashTapSink {
                layer_ids: c.target_layer_ids.clone(),
                buf: tap_buf,
                hidden: n_embd,
                t: vt,
                base: 0,
                origin: 0,
            });
            // The whole fallible verify window runs inside a closure so the Err path can
            // return the sink buffer to the ctx pool before propagating (v0.98 review
            // carry-over): five `?`s span the window, and an early return would drop
            // `cache.dflash_taps` — freeing the buffer whose ADDRESS the model-persistent
            // captured graphs bake, so the next generation's replayed tap copies would
            // write freed memory. The never-orphan invariant below now holds on EVERY
            // exit, not just the EOS/budget break.
            let verify_res = (|cache: &mut crate::cache::Cache,
                               cand: &mut Vec<u32>,
                               vgraphs: &mut Option<crate::spec::DsparkVerifyGraphs>|
             -> Result<
                (
                    Vec<u32>,
                    Option<CudaSlice<f32>>,
                    Option<crate::spec::DsparkVerifyCkpt>,
                ),
                Box<dyn std::error::Error>,
            > {
                if sp_on.is_some() || sp_gp.is_some() {
                    // SAMPLED: keep the raw verify logits — the accept walk gathers
                    // filtered p from them (argmaxes are the greedy arm's instrument,
                    // not this one's).
                    if ckpt_on {
                        let (tl, vck) =
                            self.dspark_verify_t_logits_ckpt(e, &cand[..vt], start, cache)?;
                        Ok((Vec::new(), Some(tl), Some(vck)))
                    } else {
                        Ok((
                            Vec::new(),
                            Some(self.dspark_verify_t_logits(e, &cand[..vt], start, cache)?),
                            None,
                        ))
                    }
                } else if deferred {
                    // Slice 2: verify embeds the DEVICE chain (cand layout by construction:
                    // chain_d[0] = anchor, chain_d[1..] = drafts), then ONE host sync reads
                    // chain + verify argmaxes together — the host dispatched snap + all of
                    // verify while the draft was still executing.
                    let chain_d = chain_dev.as_ref().expect("deferred implies greedy chain");
                    let g = embd_gpu.expect("deferred implies resident embed");
                    let (am_d, vck) = self.dspark_verify_t_am_ckpt_dev(
                        e,
                        chain_d,
                        vt,
                        start,
                        cache,
                        (g, embd_qt, embd_rb),
                        vgraphs.as_mut(),
                    )?;
                    let ch = e.stream().clone_dtoh(chain_d)?;
                    let am = e.stream().clone_dtoh(&am_d)?;
                    e.stream().synchronize()?;
                    cand.push(last);
                    cand.extend_from_slice(&ch[1..]);
                    Ok((am, None, Some(vck)))
                } else if ckpt_on || ckpt_gate {
                    let (vam, vck) = self.dspark_verify_t_am_ckpt(e, &cand[..vt], start, cache)?;
                    Ok((vam, None, Some(vck)))
                } else {
                    Ok((
                        self.dspark_verify_t_am(e, &cand[..vt], start, cache)?,
                        None,
                        None,
                    ))
                }
            })(&mut cache, &mut cand, vgraphs);
            let (vam, tl, vck) = match verify_res {
                Ok(v) => v,
                Err(err) => {
                    if let (Some(g), Some(taps)) = (vgraphs.as_mut(), cache.dflash_taps.take()) {
                        g.tap_bufs.insert(vt, taps.buf);
                    }
                    return Err(err);
                }
            };
            let taps = cache.dflash_taps.take().unwrap();
            // Return the tap buffer to the ctx pool IMMEDIATELY — an EOS/budget break
            // between accept and ingest must never orphan an address the captured
            // graphs bake (the next generation would alloc a fresh buffer and the
            // replayed tap copies would write freed memory). Ingest reads it borrowed.
            let tap_local: Option<CudaSlice<f32>> = match vgraphs.as_mut() {
                Some(g) => {
                    g.tap_bufs.insert(vt, taps.buf);
                    None
                }
                None => Some(taps.buf),
            };
            let tap_ref: &CudaSlice<f32> = match &tap_local {
                Some(b) => b,
                None => &vgraphs.as_ref().expect("ctx present above").tap_bufs[&vt],
            };
            ns_verify += clock(stats, e).duration_since(t2).as_nanos() as u64;

            // ---- accept ----
            // Penalized-sampled: the anchor `last` is committed THIS round unconditionally
            // (the out.push below), so it joins the window before the accept walk — verify
            // row 0's state includes it. Accepted drafts extend the window after the walk;
            // `next` joins as the anchor of ITS round.
            if pen_on {
                pen_hist.push(last);
            }
            let (m, next) = match (sp_on, tl.as_ref()) {
                (Some(sp), Some(tl)) => {
                    let w0 = pen_hist
                        .len()
                        .saturating_sub(sp.penalty_last_n.min(crate::spec::PEN_WINDOW_MAX));
                    dspark_accept_sampled(
                        e,
                        tl,
                        &cand,
                        vt,
                        n_vocab,
                        &dl,
                        prop.as_ref()
                            .expect("sampled round without a proposal record"),
                        sp,
                        &pen_hist[w0..],
                        &mut sctr,
                        &mut uctr,
                    )?
                }
                (None, Some(tl)) => {
                    let sp =
                        sp_gp.expect("logits verify without sampling is the greedy-penalised arm");
                    let w0 = pen_hist
                        .len()
                        .saturating_sub(sp.penalty_last_n.min(crate::spec::PEN_WINDOW_MAX));
                    dspark_accept_greedy_penalized(e, tl, &cand, vt, n_vocab, sp, &pen_hist[w0..])?
                }
                _ => {
                    let m = dspark_accept_prefix(&cand, &vam, vt);
                    crate::check_tokens(&vam[..=m], n_vocab)?;
                    (m, vam[m])
                }
            };
            if pen_on {
                pen_hist.extend_from_slice(&cand[1..=m]);
            }
            attempted += vt - 1;
            accepted += m;
            out.push(last);
            if eos.contains(&last) {
                break 'outer;
            }
            if emit_accepted_run(&mut out, &cand[1..=m], eos, max_new) {
                break 'outer;
            }

            // ---- commit/rollback: hybrid state cannot truncate — restore + replay kept ----
            let keep = m + 1;
            let t3 = std::time::Instant::now();
            // Slice 3: rounds whose linear column stash lives in the graphs ctx's slabs
            // commit through the slab twin (same semantics, slab-addressed sources).
            let slab_commit = vgraphs.as_ref().map(|g| g.round_slab).unwrap_or(false);
            if keep < vt {
                if ckpt_gate {
                    // GATE ARM: stash-restore, snapshot S1; then the replay oracle, snapshot
                    // S2; the two cache states must match BIT-FOR-BIT (kv lens, pos, every
                    // conv/ssm buffer). Continue from the replay state (proven identical).
                    if slab_commit {
                        self.dspark_commit_prefix_slab(
                            e,
                            &mut cache,
                            snap,
                            vgraphs.as_ref().expect("slab_commit implies ctx"),
                            keep,
                        )?;
                    } else {
                        let vck = vck.as_ref().expect("gate arm always fills the ckpt");
                        self.dspark_commit_prefix(e, &mut cache, snap, vck, keep)?;
                    }
                    // host-side state capture (NO device snapshot copies — two extra
                    // device snapshots per round OOM'd beside the 15GB trunk)
                    #[allow(clippy::type_complexity)]
                    // allow: one-shot composite type; naming it would hide the shape that matters at the call site
                    let capture = |cache: &Cache| -> Result<
                        (usize, Vec<Option<usize>>, Vec<(Vec<f32>, Vec<f32>)>),
                        Box<dyn std::error::Error>,
                    > {
                        let mut lens = Vec::new();
                        let mut states = Vec::new();
                        for il in 0..cache.kv.len() {
                            lens.push(cache.kv[il].as_ref().map(|k| k.len));
                            if let Some(rl) = &cache.recur[il] {
                                states.push((e.dtoh(&rl.conv_state)?, e.dtoh(&rl.ssm_state)?));
                            }
                        }
                        Ok((cache.pos, lens, states))
                    };
                    let (p1, l1, st1) = capture(&cache)?;
                    crate::pp::restore_cache_checkpoint(e, self, None, &mut cache, snap)?;
                    let ram = self.dspark_verify_t_am(e, &cand[..keep], start, &mut cache)?;
                    assert_eq!(
                        &ram[..],
                        &vam[..keep],
                        "prefix replay must reproduce the verify argmaxes"
                    );
                    let (p2, l2, st2) = capture(&cache)?;
                    assert_eq!(p1, p2, "ckpt-gate: pos mismatch");
                    assert_eq!(l1, l2, "ckpt-gate: kv_len mismatch");
                    for (il, ((c1, s1v), (c2, s2v))) in st1.iter().zip(&st2).enumerate() {
                        let bits = |a: &[f32], b: &[f32]| {
                            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
                        };
                        assert!(
                            bits(c1, c2),
                            "ckpt-gate: linear layer {il} conv state differs"
                        );
                        assert!(
                            bits(s1v, s2v),
                            "ckpt-gate: linear layer {il} ssm state differs"
                        );
                    }
                } else if slab_commit {
                    // STASH ARM, slab twin (slice 3): same restore, slab-addressed.
                    self.dspark_commit_prefix_slab(
                        e,
                        &mut cache,
                        snap,
                        vgraphs.as_ref().expect("slab_commit implies ctx"),
                        keep,
                    )?;
                } else if let Some(vck) = vck.as_ref() {
                    // STASH ARM (default): column-state restore, no replay forward.
                    self.dspark_commit_prefix(e, &mut cache, snap, vck, keep)?;
                } else {
                    // REPLAY ARM (MEMRA_DSPARK_CKPT=0): the original snapshot+replay oracle.
                    crate::pp::restore_cache_checkpoint(e, self, None, &mut cache, snap)?;
                    debug_assert_eq!(cache.pos, start, "rollback landed off the round start");
                    let ram = self.dspark_verify_t_am(e, &cand[..keep], start, &mut cache)?;
                    if sp_on.is_none() {
                        // the argmax-reproduction oracle is greedy-only; the sampled arm
                        // replays purely to rebuild the cache state.
                        debug_assert_eq!(
                            &ram[..],
                            &vam[..keep],
                            "prefix replay must reproduce the verify argmaxes"
                        );
                    }
                }
            }
            ns_roll += clock(stats, e).duration_since(t3).as_nanos() as u64;

            // ---- ingest the kept rows' ctx features into the draft KV ----
            let t4 = std::time::Instant::now();
            {
                let tv = e.view(tap_ref, vt * n_taps * n_embd);
                let keep_view = tv.slice(0..keep * n_taps * n_embd);
                let mut kept = e.uninit(keep * n_taps * n_embd)?;
                e.copy_view_into(&mut kept, 0, &keep_view, keep * n_taps * n_embd)?;
                let f = draft.ctx_features(e, &kept, keep)?;
                let pos_k: Vec<i32> = ((ctx_len as i32)..(ctx_len + keep) as i32).collect();
                draft.ingest_ctx(e, &mut dkv, &f, &pos_k, keep)?;
                ctx_len += keep;
            }
            ns_ingest += clock(stats, e).duration_since(t4).as_nanos() as u64;
            last = next;
            // Ladder update only: under confidence policies vt is recomputed
            // from the accept-rate head or DFlash2 selector-q every round.
            if !vt_policy.is_confidence() && adapt {
                vt = ladder_vt(m, vt_cap);
            }
        }
        if stats {
            let ms = |n: u64| n as f64 / 1e6;
            eprintln!(
                "[dspark-q38] acceptance {accepted}/{attempted} = {:.3} rounds={rounds} \
                 draft={:.1}ms snap={:.1}ms verify={:.1}ms rollback+replay={:.1}ms ingest={:.1}ms",
                accepted as f64 / attempted.max(1) as f64,
                ms(ns_draft),
                ms(ns_snap),
                ms(ns_verify),
                ms(ns_roll),
                ms(ns_ingest)
            );
        }
        Ok(out)
    }
}

// ================= DSpark SERVING session (lane/dspark-q38-recover serve route) =========
// Burst-scoped state for the worker's dspark spec arm — the qwen-hybrid twin of
// GemmaSpecSession. Holds the trunk cache + draft KV + the round loop's carry state
// (`last`, ctx_len, adaptive vt) so the scheduler round-robins other sessions between
// bursts. The round body is generate_spec_dspark's loop, hoisted; that bin arm stays the
// banked oracle (E2E gate), and the serve-route smoke gates this twin byte-identical to
// a spec-off boot over the real HTTP surface. Exactness contract unchanged: the target's
// verify argmax decides every committed token, so the stream equals plain greedy BY
// CONSTRUCTION on every accept path (ckpt stash, gate, replay).
fn take_dspark_prefix_capture(
    slot: &mut Option<crate::spec::SpecBoundaryCapture>,
) -> Option<crate::spec::SpecBoundaryCapture> {
    slot.take()
}

/// Deterministic preflight for the serving session's prompt-headroom requirement. Kept pure so
/// the worker can make the same decision before choosing whether to consume a prefix entry.
pub fn dspark_spec_prompt_fits(
    prompt_len: usize,
    ctx_cap: usize,
    block_size: usize,
    sliding_window: usize,
    is_dflash2: bool,
) -> bool {
    // PRIME FLOOR (incident 2026-08-25, second hit — the one that actually took prod down
    // twice). This predicate is the ONE admission gate the worker consumes for the dspark
    // route, and it only ever checked the ctx CEILING. A prompt shorter than
    // `PRIME_MIN_T` was therefore admitted and then panicked inside the cold prime, because
    // `prime_cache`'s batched arm asserts `T >= PRIME_MIN_T` and has no tokenwise twin that
    // fills the DFlash tap sink. A panic there is not a failed request: the GPU worker
    // exits 70 (poisoned-context contract) and every live session on the box dies, then the
    // guard relaunches into the same prompt — 20 panics and ~5 min of edge 502s on box10,
    // and a second loop on BOTH boxes when the route was redeployed. The trigger is
    // ordinary traffic: "Say OK." is 5 tokens, and our own watchdog sends that class.
    // Below the floor the route simply declines and the request serves on the plain path.
    if prompt_len < crate::hybrid_forward::PRIME_MIN_T {
        return false;
    }
    let max_ctx = if is_dflash2 {
        ctx_cap
    } else {
        ctx_cap.min(sliding_window)
    };
    prompt_len
        .checked_add(block_size)
        .and_then(|n| n.checked_add(8))
        .is_some_and(|need| need <= max_ctx)
}

pub struct DsparkSpecSession {
    pub cache: crate::cache::Cache,
    /// One-shot prompt-end state for the worker's cross-request prefix cache. DFlash has no
    /// restorable draft plane, so this capture deliberately carries trunk snapshot + logits
    /// only; low-load DFlash requests ignore the resulting trunk-only entry while a later
    /// shed-to-plain request can consume it.
    prefix_capture: Option<crate::spec::SpecBoundaryCapture>,
    dkv: DflashKv,
    last: u32,
    ctx_len: usize,
    vt: usize,
    pub rounds: usize,
    max_ctx: usize,
    done: bool,
    /// Engine-bundle slice 1: persistent batched snapshot (buffers + pointer tables live
    /// with the session so bursts reuse them). None until the first round; stays None —
    /// legacy per-layer snapshot — when `snapb_off`.
    snapb: Option<DsparkSnapBatch>,
    snapb_off: bool,
    /// SAMPLED ADMISSION (T>0, lane/dspark-sampled-admission-20260820): the request's
    /// sampling config (None/temp==0 = the greedy route, byte-identical). Fixed for the
    /// session — the worker's admission owns the sampler identity.
    sampling: Option<crate::spec::SpecSampling>,
    /// Philox event counters, session-owned so randomness never repeats across bursts
    /// (the frspec session-continuity law): `sctr` = device sampling events (boundary,
    /// draft chain, bonus, residual), `uctr` = host uniforms (selector walk, accept tests).
    sctr: u32,
    uctr: u32,
    /// Penalized-sampled window (lane/dspark-penalized-sampled-20260821): seeded from
    /// the prompt tail (`pen_window_seed`), extended with every committed token, carried
    /// across bursts so a burst boundary never resets the stream the client asked us to
    /// penalize. Empty (and never touched) when the request carries no penalties.
    pen_hist: Vec<u32>,
    /// Set by `dspark_spec_session_from_restored`: the session was born from a prefix entry
    /// and has drawn its provisional boundary token from the ENTRY's logits. When a suffix
    /// prime follows (a partial restore), that draw is not part of the request's stream: a cold
    /// prime of the same prompt draws its boundary token as event 0 after the full prompt.
    /// The first resume rewinds the sampling counter to 0 so the restored stream draws the
    /// same events as the cold one (memra#1031 gate: before this, every sampled partial
    /// restore was shifted by one Philox event from its first token).
    restored_boundary_pending: bool,
    /// THE POOL REWIND TARGET (memra#1093): the position of a prime-boundary capture this session
    /// published, and the worker's identity for the prefix entry that holds it
    /// (`set_rewind_boundary`). That entry holds the trunk's recurrent state there and the drafter
    /// keeps that window softly (`DflashKv::keep`), so a parked session can rewind to it
    /// (`rewind_to_boundary`) instead of resuming from decode-written rows.
    boundary: Option<(usize, u64)>,
}

/// The verify-width ladder's starting value for a drafter: anchor plus every draft
/// (`MEMRA_DFLASH_VERIFY_T` pins it, clamped to `2..=n_drafts + 1`).
fn dspark_vt_cap(draft: &DflashDraft) -> usize {
    let nd = DsparkHarvest::for_draft(draft).n_drafts(draft.cfg.block_size);
    std::env::var("MEMRA_DFLASH_VERIFY_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(nd + 1)
        .clamp(2, nd + 1)
}

fn dspark_commit_limit(
    accepted_keep: usize,
    burst_out_len: usize,
    request_room: usize,
) -> (usize, bool) {
    let public_room = request_room.saturating_sub(burst_out_len);
    debug_assert!(public_room > 0);
    let keep = accepted_keep.min(public_room);
    (keep, keep < accepted_keep)
}

impl DsparkSpecSession {
    /// Canonical trunk and draft state planes, without transient verification snapshots.
    pub fn kv_plane_bytes(&self) -> (usize, usize) {
        let (used, capacity) = self.cache.kv_plane_bytes();
        let draft = self.dkv.kv_plane_bytes();
        (used + draft, capacity + draft)
    }
    /// How many trailing draft-KV rows a restore must carry for the drafter to be
    /// indistinguishable from one that cold-primed: the sliding window plus one block.
    ///
    /// WHY A TAIL IS SUFFICIENT, and why this is a fact about THIS export rather than a hope:
    /// every DFlash2 draft layer is `sliding_attention` (the port asserts
    /// `cfg.layer_sliding.iter().all(|&s| s)` at load and refuses otherwise), so the windowed
    /// SDPA never reads a key below the current block's window floor
    /// (`sdpa_naive_w_lo`, whose bit-identity at Tkv 4104 and legacy launch failure are both
    /// pinned by kernel_check). A round at context `pos` therefore reads rows
    /// `[pos - window + 1, pos + block)` and nothing older. Storing that tail is storing
    /// everything the drafter can observe.
    ///
    /// SIZE, the reason this is affordable at all: 5 layers x (2048 + 16) rows x 8 kv x 128
    /// dim x 4 B x 2 (k+v) is ~85 MB, against ~1,057 MB for the trunk planes of a
    /// 30k-token entry. Storing the FULL draft history instead would be ~1,229 MB — more than
    /// the trunk entry itself — which is what makes the tail the only viable form.
    pub fn draft_tail_rows(&self) -> usize {
        self.dkv.cfg_window_rows()
    }

    /// The drafter's KV, for a worker publishing the tail into its cross-request prefix cache.
    pub fn draft_kv(&self) -> &DflashKv {
        &self.dkv
    }
}

/// The tail-import refusal arms, PURE so they are testable without CUDA. These are the fence
/// in front of the deliberate uninitialised-rows-below-`base` design: rows the import does not
/// copy are unreadable ONLY if the tail actually covers the drafter's window ending exactly at
/// the logical length — every arm here is what makes that "only if" hold. A refusal that
/// silently stopped firing would let a session attend garbage without crashing, which is the
/// silent-quality-loss class, so each arm names itself.
///
/// `tail_floor` (lane/spec-exclusions-20260902): the EXPORTER's context floor, `0` for
/// every tail a cold-primed drafter publishes (the pre-lane rule verbatim). A floor-bearing
/// exporter (`DflashKv::new_cold_at`, or itself a short-tail import) never owned rows below
/// it, so its tail legitimately covers only `[floor, len)`; the coverage rule then asks for
/// everything readable ABOVE the floor. A short tail whose exporter had NO floor is still the
/// refusal it always was.
#[allow(clippy::too_many_arguments)]
pub fn tail_geometry_ok(
    tail_layers: usize,
    tail_row_bytes: usize,
    tail_base: usize,
    tail_rows: usize,
    tail_len: usize,
    tail_floor: usize,
    kv_layers: usize,
    kv_row_bytes: usize,
    kv_window_rows: usize,
    cap: usize,
) -> Result<(), &'static str> {
    if tail_layers != kv_layers {
        return Err("layer count differs from the live drafter");
    }
    if tail_row_bytes != kv_row_bytes {
        return Err("row geometry differs from the live drafter");
    }
    if tail_len > cap {
        return Err("logical length exceeds the session cap");
    }
    if tail_base.checked_add(tail_rows) != Some(tail_len) {
        return Err("tail does not end at its own logical length");
    }
    if tail_floor > tail_base {
        return Err("tail starts below its exporter's context floor");
    }
    // The whole point of the tail: it must cover everything a round can read. A shorter
    // tail than the window is only acceptable when the tail IS the entire history above the
    // exporter's floor (floor 0: the entire history).
    if tail_rows < kv_window_rows.min(tail_len - tail_floor) {
        return Err("tail shorter than the drafter's readable window");
    }
    Ok(())
}

/// A DFlash draft-KV tail, per drafter layer, ready to ride a cross-request prefix-cache
/// entry: `(k, v)` f32 rows covering absolute positions `[base, base + rows)`.
///
/// Only the tail travels, and that is a fact about this export rather than an optimisation:
/// every DFlash2 draft layer is `sliding_attention` (the port asserts it at load), so a round
/// at context `pos` reads rows `[pos - window + 1, pos + block)` and nothing older. Storing
/// the whole history for a 30k-token prompt would be ~1,229 MB — MORE than the ~1,057 MB of
/// trunk planes it would ride with; the tail is ~85 MB.
pub struct DflashKvTail {
    pub layers: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    /// Absolute position of the first stored row.
    pub base: usize,
    /// Rows stored per layer.
    pub rows: usize,
    /// Logical length the KV had when exported (`= pos`), so an import can restore the same
    /// absolute row addressing the rope positions were baked against.
    pub len: usize,
    /// Bytes per row per layer, carried so an import cannot disagree about the geometry.
    pub row_bytes: usize,
    /// The exporter's context floor (`DflashKv::floor`): `0` for every tail a cold-primed
    /// drafter publishes; the first row the exporter ever owned otherwise. Travels with the
    /// tail so `tail_geometry_ok` can tell a legitimately short tail (nothing below the
    /// floor ever existed) from a truncated one, and so the import inherits the floor.
    pub floor: usize,
}

impl DflashKvTail {
    /// Validate before allocating the destination. Admission and import share this check.
    pub fn validate_restore(&self, cfg: &DflashCfg, cap: usize) -> Result<(), &'static str> {
        tail_geometry_ok(
            self.layers.len(),
            self.row_bytes,
            self.base,
            self.rows,
            self.len,
            self.floor,
            cfg.n_layer,
            cfg.n_kv * cfg.head_dim * std::mem::size_of::<f32>(),
            cfg.window_rows(),
            cap,
        )?;
        let elements = self
            .rows
            .checked_mul(self.row_bytes / std::mem::size_of::<f32>())
            .ok_or("draft tail size overflow")?;
        if self
            .layers
            .iter()
            .any(|(k, v)| k.len() != elements || v.len() != elements)
        {
            return Err("draft tail storage differs from its geometry");
        }
        Ok(())
    }

    pub fn bytes(&self) -> usize {
        self.layers.len() * self.rows * self.row_bytes * 2
    }
}

impl DflashKv {
    /// The tail [`Self::export_tail`] cuts at `upto`: the exporter's floor there and the rows
    /// the tail holds. `None` when there is nothing to publish.
    fn tail_rows(&self, upto: usize) -> Option<(usize, usize)> {
        if upto == 0 || upto > self.len {
            return None;
        }
        // Never below the floor: a floor-bearing KV owns no rows there (doc on `floor`), and
        // a tail with nothing above the floor has nothing to publish.
        let floor = self.floor.min(upto);
        let rows = self.window_rows.min(upto - floor);
        (rows > 0).then_some((floor, rows))
    }

    /// Device bytes [`Self::export_tail`] allocates at `upto` (`DflashKvTail::bytes` of the tail
    /// it returns), known before the export so a publisher can reserve the room first; 0 when
    /// the export publishes nothing.
    pub fn tail_bytes(&self, upto: usize) -> usize {
        self.tail_rows(upto)
            .filter(|&(_, rows)| upto - rows >= self.base)
            .map_or(0, |(_, rows)| self.k.len() * rows * self.row_bytes * 2)
    }

    /// Copy out the readable tail ending at `upto` (see `DflashKvTail`). `None` when there is
    /// nothing to publish or an allocation fails — publication is always optional.
    ///
    /// `upto` IS NOT `self.len`, and conflating them was the bug the first exactness-gate run
    /// caught: publication happens at the scheduler's drain sweep, by which time the session
    /// has committed generated rows, so `len` had run 35 rows past the capture boundary and
    /// every restore was refused with `draft KV len 30364 != prompt 30329`. The trunk planes
    /// are copied at the capture `pos` for the same reason; the tail must agree with them.
    pub fn export_tail(&self, e: &Engine, upto: usize) -> Option<DflashKvTail> {
        let (floor, rows) = self.tail_rows(upto)?;
        let rowsz = self.row_bytes / std::mem::size_of::<f32>();
        let base = upto - rows;
        if base < self.base {
            // Ring: those rows were compacted away. Only reachable if a capture was not pinned
            // before the compaction that would have needed it — loud, because a silent None
            // here reads downstream as "restore declined" with no cause.
            eprintln!(
                "[dspark] export_tail({upto}): rows [{base}, {}) are below the ring base {} — \
                 the capture was not pinned; declining the tail",
                base + rows,
                self.base
            );
            return None;
        }
        let src = self.phys(base) * rowsz;
        let mut layers = Vec::with_capacity(self.k.len());
        for li in 0..self.k.len() {
            let (Ok(mut k), Ok(mut v)) = (e.uninit(rows * rowsz), e.uninit(rows * rowsz)) else {
                return None;
            };
            if e.copy_range_into(&mut k, 0, &self.k[li], src, rows * rowsz)
                .is_err()
                || e.copy_range_into(&mut v, 0, &self.v[li], src, rows * rowsz)
                    .is_err()
            {
                return None;
            }
            layers.push((k, v));
        }
        Some(DflashKvTail {
            layers,
            base,
            rows,
            len: upto,
            row_bytes: self.row_bytes,
            floor,
        })
    }

    /// Rebuild a draft KV from a published tail: a fresh allocation at `cap`, the tail copied
    /// back to the SAME absolute rows it came from, and `len` restored so the next round
    /// addresses positions exactly as a cold-primed session would.
    ///
    /// Rows below `tail.base` are ZEROED, not left uninitialised. The clipped SDPA never reads
    /// below the block's window floor, but the legacy full-scan kernel (removed 2026-09-05)
    /// scanned EVERY row into the score and the
    /// output, relying on masked rows contributing exactly zero — an identity that holds only
    /// for finite data (`0.0 * NaN = NaN`, and an uninit K row can produce a NaN score that
    /// poisons the softmax sum). Zeros keep that identity on both kernel arms, so a clip
    /// rollback on a restore-armed box stays byte-exact instead of decoding silent garbage
    /// (review round 3). Rows above `tail.len` stay uninit — equally unwritten and unread in
    /// the cold path, so restored matches cold there.
    ///
    /// This function still REFUSES rather than trusts the window math — if the tail does not
    /// cover the window, the caller gets `None` and must cold-prime.
    ///
    /// FLOOR-BEARING TAILS (lane/spec-exclusions-20260902): a tail whose exporter had a
    /// context floor covers only `[floor, len)` and the import inherits `floor = tail.base`
    /// (the first row it actually owns), so the round attention never reads the zero rows
    /// below it (the clipped kernel, `d2_windowed_attn`). Full tails keep `floor = 0` and the
    /// pre-lane program exactly.
    pub fn from_tail(e: &Engine, cfg: &DflashCfg, cap: usize, tail: &DflashKvTail) -> Option<Self> {
        if let Err(why) = tail.validate_restore(cfg, cap) {
            eprintln!("[dspark] tail import refused: {why}");
            return None;
        }
        let mut kv = Self::new(e, cfg, cap).ok()?;
        // A short tail (rows below the window because the exporter never owned them) makes
        // this KV floor-bearing; a full tail from a floored exporter does not need the floor
        // (every readable row is present) and keeps the pre-lane program.
        let rowsz = kv.row_bytes / std::mem::size_of::<f32>();
        if dflash_kv_ring_on() {
            // The imported tail IS the resident window: logical `tail.base` at physical 0.
            // Nothing below it is zero-filled because nothing below it exists.
            kv.base = tail.base;
        }
        let dst = kv.phys(tail.base) * rowsz;
        for li in 0..kv.k.len() {
            let (src_k, src_v) = &tail.layers[li];
            if dst > 0 {
                // Finite zeros below the tail: the legacy full-scan kernel reads them (see the
                // doc above); NaN in either K or V poisons the row's contribution.
                e.memset_zeros_view(&mut kv.k[li].slice_mut(0..dst)).ok()?;
                e.memset_zeros_view(&mut kv.v[li].slice_mut(0..dst)).ok()?;
            }
            e.copy_range_into(&mut kv.k[li], dst, src_k, 0, tail.rows * rowsz)
                .ok()?;
            e.copy_range_into(&mut kv.v[li], dst, src_v, 0, tail.rows * rowsz)
                .ok()?;
        }
        kv.len = tail.len;
        // A short tail (rows below the window because the exporter never owned them) makes
        // this KV floor-bearing; the clipped round attention raises its window floor to it.
        if tail.rows < kv.window_rows.min(tail.len) {
            kv.floor = tail.base;
        }
        Some(kv)
    }

    /// Rows a restore must carry (see `DsparkSpecSession::draft_tail_rows`). Stored here
    /// because `DflashKv` owns the row geometry; the value comes from the drafter cfg.
    pub fn cfg_window_rows(&self) -> usize {
        self.window_rows
    }

    /// Bytes per row per layer (`n_kv * head_dim * 4`), the unit both the export and the
    /// import address rows in.
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Number of draft layers, i.e. how many per-layer planes an export produces.
    pub fn n_layer(&self) -> usize {
        self.k.len()
    }
}

impl DsparkSpecSession {
    pub fn cache_max_ctx(&self) -> usize {
        self.max_ctx
    }
    pub fn finished(&self) -> bool {
        self.done
    }
    pub fn pos(&self) -> usize {
        self.cache.pos
    }
    /// Drain the prompt-end prefix capture exactly once. Publication is worker-owned so it can
    /// apply namespace isolation, dedupe and the shared byte budget at the scheduler boundary.
    pub fn take_prefix_capture(&mut self) -> Option<crate::spec::SpecBoundaryCapture> {
        // The ring pin outlives the capture until the worker has exported the tail (the
        // export happens in the same publish, right after this take); `release_capture_pin`
        // lets the ring compact past those rows again.
        take_dspark_prefix_capture(&mut self.prefix_capture)
    }

    /// The worker published this session's capture at `pos` as the prefix entry it knows as
    /// `entry`: that boundary becomes the session's rewind target (replacing any earlier one).
    pub fn set_rewind_boundary(&mut self, pos: usize, entry: u64) {
        self.boundary = Some((pos, entry));
    }

    /// Called by the worker once the published tail is exported (or the publish was refused).
    /// The hard pin goes; the drafter window below the boundary stays as a soft keep, which
    /// costs nothing and is what a later `rewind_to_boundary` needs.
    pub fn release_capture_pin(&mut self) {
        self.dkv.set_pin(None);
        self.dkv.set_keep(self.boundary.map(|(pos, _)| pos));
    }

    /// Where `rewind_to_boundary` would rewind to, and the prefix entry holding that state.
    pub fn rewind_boundary(&self) -> Option<(usize, u64)> {
        self.boundary
    }

    /// The context the session's planes are allocated for (trunk cache and drafter). A reseated
    /// session's round guard (`max_ctx`, `cache_max_ctx`) is its request's cold value, which can
    /// be smaller; a later request up to this size can still take the session.
    pub fn alloc_ctx(&self) -> usize {
        self.cache.max_ctx.min(self.dkv.cap)
    }

    /// THE DSPARK-POOL REWIND (memra#1093). A DFlash target is a GDN hybrid, and a retired
    /// session's rows past its prompt were written by verify and decode, off the prime grid, so
    /// resuming at the parked end would prime the next turn from state no cold prime computes
    /// (the pool grid law, docs/SERVING.md). This cuts the session back to its rewind target `g`
    /// (`set_rewind_boundary`), with `conv`/`ssm` the recurrent planes of the prefix entry the
    /// worker published from that capture:
    /// * trunk: full-attention rows `[0, g)` are the prime's own (append-only), and the
    ///   recurrent state is the prime's state at `g` (`Cache::rewind_recurrent_from`);
    /// * drafter: rows `[g - window, g)` are the prime's own and still resident
    ///   (`dkv_rewind_refusal`), which is every row a later round can read below `g`.
    ///
    /// The session is then the one a cold prime of the first `g` tokens leaves, so a resume
    /// that primes the rest of a prompt from `g` (on the grid) is the cold program for that
    /// prompt. `g` must be on the prime grid. Every refusal comes before the first write; an
    /// `Err` from a device copy leaves a session the caller must drop.
    pub fn rewind_to_boundary(
        &mut self,
        e: &Engine,
        conv: &[Option<CudaSlice<f32>>],
        ssm: &[Option<CudaSlice<f32>>],
    ) -> Result<usize, String> {
        let (g, _) = self.boundary.ok_or("no published prime-boundary capture")?;
        if self.prefix_capture.is_some() {
            return Err("a capture is still pending publication".into());
        }
        if g < crate::hybrid_forward::PRIME_MIN_T || !g.is_multiple_of(Engine::gdn_chunk_size()) {
            return Err(format!("boundary {g} is off the prime grid"));
        }
        if let Some(why) = dkv_rewind_refusal(
            g,
            self.dkv.len,
            self.dkv.base,
            self.dkv.floor,
            self.dkv.window_rows,
        ) {
            return Err(why.into());
        }
        self.cache
            .rewind_recurrent_from(e, g, conv, ssm)
            .map_err(|err| err.to_string())?;
        self.dkv.rewind_to(g)?;
        // The entry's planes are borrowed: finish the copies before its owner can free them.
        e.stream().synchronize().map_err(|err| err.to_string())?;
        self.ctx_len = g;
        self.done = false;
        self.boundary = None;
        Ok(g)
    }

    /// Seat a REWOUND session for the request that resumes it, field for field as a cold prime
    /// seats a new one: that request's sampler (its seed included), fresh Philox counters, the
    /// penalty window seeded from `prefix` (the `g` resumed tokens), the verify ladder at its
    /// start, and the round guard `max_ctx` at that request's cold value for `ctx_cap` (the
    /// parked request's larger cap would let rounds run where the cold run stops at
    /// ContextFull). The allocation stays (`alloc_ctx`). A rewound session is a new stream, not
    /// a continuation of the parked one, which is what makes a sampled resume draw the cold
    /// run's events. `Err` when `ctx_cap` exceeds the allocation.
    pub fn reseat_for_request(
        &mut self,
        draft: &DflashDraft,
        sampling: Option<crate::spec::SpecSampling>,
        prefix: &[u32],
        ctx_cap: usize,
    ) -> Result<(), String> {
        let max_ctx = if draft.dflash2.is_some() {
            ctx_cap
        } else {
            ctx_cap.min(draft.cfg.sliding_window)
        };
        if max_ctx > self.alloc_ctx() {
            return Err(format!(
                "request cap {max_ctx} exceeds the session's {} rows",
                self.alloc_ctx()
            ));
        }
        self.max_ctx = max_ctx;
        self.pen_hist = match sampling.as_ref().filter(|s| s.pen_on()) {
            Some(sp) => crate::spec::pen_window_seed(&[], prefix, sp.penalty_last_n),
            None => Vec::new(),
        };
        self.sampling = sampling;
        self.sctr = 0;
        self.uctr = 0;
        self.restored_boundary_pending = false;
        self.vt = dspark_vt_cap(draft);
        self.rounds = 0;
        Ok(())
    }

    /// Ring bookkeeping for a capture at `pos`: keep `[pos - window, pos)` resident.
    fn pin_capture(&mut self) {
        let pos = self.prefix_capture.as_ref().map(|c| c.pos);
        self.dkv.set_pin(pos);
    }
    /// DEMOTION HANDOFF (lane/dspark-spec-gate-demote, 2026-08-24): consume this session and
    /// hand its trunk cache + next-token prediction to the plain batched-decode path — the
    /// dspark twin of [`crate::spec::SpecSession::into_demoted`].
    ///
    /// WHY THIS IS EXACT (greedy). The burst-boundary invariant is `cache.pos == prompt rows
    /// + emitted tokens`: each round commits exactly `m+1` trunk rows (anchor + accepted
    /// drafts) and emits exactly those `m+1` tokens, so every emitted token has its KV row
    /// and nothing else does. `last` is the verify argmax at the LAST committed row — and
    /// verify-column argmax equality with plain decode is the very property the dspark E2E
    /// byte-identity gate pins (`dspark_q38_gate`: ALL EXACT). Handing (cache, last) to the
    ///   batched path therefore continues the stream from a state indistinguishable from one
    ///   the batched path produced itself.
    ///
    /// Unlike the MTP twin there is no carried-pending shape: the round commits its bonus
    /// inside the burst, so a session at a burst boundary is ALWAYS in handoff shape. The
    /// caller still cross-checks `pos()` against its fed-token count (a budget-clamped
    /// overshoot leaves cache rows past the public stream — those sessions finish, never
    /// demote). The draft KV, snapshot buffers and philox counters are DROPPED here
    /// (freeing their VRAM): the batched path never drafts, and the handoff is one-way.
    ///
    /// SAMPLED sessions (lane/batch-spec, 2026-11-01): `last` is the round's DRAWN
    /// bonus/residual token, not yet emitted, so emitting it next is what the spec stream
    /// would do. The plain sampler then draws from the same Philox space, so the caller must
    /// read [`Self::philox_event_ctr`] BEFORE this call and start the row's plain draws there
    /// (the worker's `demoted_philox_base` states the rule and why reusing the spec events'
    /// counters would not be an exact sample).
    pub fn into_demoted(self) -> (crate::cache::Cache, u32) {
        (self.cache, self.last)
    }

    /// The first device sampling event (`sctr`) this session has NOT consumed. A demoted
    /// sampled row continues its plain draws from here so no gumbel noise vector is reused.
    pub fn philox_event_ctr(&self) -> u32 {
        self.sctr
    }
}

/// Owned cold or resumed serving prime. Drop on cancellation/error; never re-park
/// partially primed caches. Use `dspark_prime_walker` to advance through the shared driver.
pub struct DsparkPrimeState {
    taps: DflashTapPrime,
    mode: DsparkPrimeMode,
}

enum DsparkPrimeMode {
    Cold {
        cache: crate::cache::Cache,
        dkv: DflashKv,
        max_ctx: usize,
        sampling: Option<crate::spec::SpecSampling>,
        capture: DsparkCapture,
        boundary_capture: Option<crate::spec::SpecBoundaryCapture>,
        oracle: Option<DflashPrimeOracle>,
    },
    Resume(DsparkSpecSession),
}

pub struct DsparkPrimeWalker<'a> {
    model: &'a crate::hybrid::HybridModel,
    e: &'a Engine,
    draft: &'a DflashDraft,
    state: &'a mut Option<DsparkPrimeState>,
}

impl DsparkPrimeWalker<'_> {
    fn taps(&mut self) -> Result<DflashTapWalker<'_>, crate::prime_walker::PrimeError> {
        let state = self
            .state
            .as_mut()
            .ok_or("DFlash prime already finalized")?;
        let (cache, dkv, boundary, oracle) = match &mut state.mode {
            DsparkPrimeMode::Cold {
                cache,
                dkv,
                boundary_capture,
                oracle,
                ..
            } => (cache, dkv, boundary_capture, oracle.as_mut()),
            DsparkPrimeMode::Resume(sess) => (
                &mut sess.cache,
                &mut sess.dkv,
                &mut sess.prefix_capture,
                None,
            ),
        };
        Ok(DflashTapWalker {
            model: self.model,
            e: self.e,
            draft: self.draft,
            cache,
            dkv,
            state: &mut state.taps,
            boundary,
            oracle,
        })
    }
}

impl crate::prime_walker::PrimeWalker for DsparkPrimeWalker<'_> {
    type Output = DsparkSpecSession;

    fn remaining_chunks(&self) -> usize {
        self.state
            .as_ref()
            .map_or(0, |s| s.taps.ranges.len() - s.taps.cursor)
    }

    fn advance_chunk(
        &mut self,
    ) -> Result<crate::prime_walker::PrimeChunk, crate::prime_walker::PrimeError> {
        let _numeric = self.model.enter_numeric();
        self.taps()?.advance_chunk()
    }

    fn finish(mut self) -> Result<Self::Output, crate::prime_walker::PrimeError> {
        let _numeric = self.model.enter_numeric();
        let logits = crate::prime_walker::finish_prime(self.taps()?)?;
        let DsparkPrimeState { taps, mode } =
            self.state.take().ok_or("DFlash prime already finalized")?;
        let tokens = taps.tokens;
        // Drop carry storage before the optional prompt-end snapshot, matching the
        // synchronous lifetime and avoiding extra retained HBM at finalization.
        drop(taps.batch);
        match mode {
            DsparkPrimeMode::Cold {
                cache,
                dkv,
                max_ctx,
                sampling,
                capture,
                boundary_capture,
                oracle,
            } => self.model.finish_dspark_cold_prime(
                self.e,
                self.draft,
                &tokens,
                cache,
                dkv,
                max_ctx,
                sampling,
                capture,
                boundary_capture,
                oracle,
                logits,
            ),
            DsparkPrimeMode::Resume(mut sess) => {
                self.model
                    .finish_dspark_resume_prime(self.e, &mut sess, &tokens, logits)?;
                Ok(sess)
            }
        }
    }
}

/// Saved tap-prime state. The 256-row carry and its device storage survive scheduler
/// returns; an ingestion batch is never flushed merely because a trunk chunk yielded.
struct DflashTapPrime {
    tokens: Vec<u32>,
    ranges: Vec<(usize, usize)>,
    cursor: usize,
    split: Option<usize>,
    pos0: usize,
    width: usize,
    carry: TapBatchCarry,
    batch: CudaSlice<f32>,
    final_logits: Option<Vec<f32>>,
    max_chunk: usize,
}

impl DflashTapPrime {
    fn new(
        model: &crate::hybrid::HybridModel,
        e: &Engine,
        draft: &DflashDraft,
        tokens: &[u32],
        pos0: usize,
        split: Option<usize>,
    ) -> Result<Self, crate::prime_walker::PrimeError> {
        if tokens.is_empty() {
            return Err("DFlash prime requires a nonempty prompt".into());
        }
        let tp = tokens.len();
        let width = draft.cfg.target_layer_ids.len() * model.cfg.n_embd as usize;
        let carry = TapBatchCarry::new(tp, pos0);
        let batch = e.uninit(carry.capacity * width)?;
        let segments = match split {
            Some(b) => vec![(0, b), (b, tp)],
            None => vec![(0, tp)],
        };
        let ranges = segments
            .into_iter()
            .flat_map(|(lo, hi)| {
                crate::hybrid_forward::prime_chunk_ranges(
                    hi - lo,
                    model.layers.len(),
                    model.gdn_prime_grid_on(),
                    model.swa_ring_on(),
                )
                .into_iter()
                .map(move |(start, end)| (lo + start, lo + end))
            })
            .collect();
        Ok(Self {
            tokens: tokens.to_vec(),
            ranges,
            cursor: 0,
            split,
            pos0,
            width,
            carry,
            batch,
            final_logits: None,
            max_chunk: 0,
        })
    }
}

struct DflashTapWalker<'a> {
    model: &'a crate::hybrid::HybridModel,
    e: &'a Engine,
    draft: &'a DflashDraft,
    cache: &'a mut crate::cache::Cache,
    dkv: &'a mut DflashKv,
    state: &'a mut DflashTapPrime,
    boundary: &'a mut Option<crate::spec::SpecBoundaryCapture>,
    oracle: Option<&'a mut DflashPrimeOracle>,
}

impl crate::prime_walker::PrimeWalker for DflashTapWalker<'_> {
    type Output = Vec<f32>;

    fn remaining_chunks(&self) -> usize {
        self.state.ranges.len() - self.state.cursor
    }

    fn advance_chunk(
        &mut self,
    ) -> Result<crate::prime_walker::PrimeChunk, crate::prime_walker::PrimeError> {
        let _numeric = self.model.enter_numeric();
        use crate::cache::DflashTapSink;
        let (start, end) = *self
            .state
            .ranges
            .get(self.state.cursor)
            .ok_or("DFlash prime exhausted")?;
        let e = self.e;
        let draft = self.draft;
        let cache = &mut *self.cache;
        let dkv = &mut *self.dkv;
        let boundary = &mut *self.boundary;
        let oracle = &mut self.oracle;
        let DflashTapPrime {
            tokens,
            split,
            pos0,
            width,
            carry,
            batch,
            final_logits,
            max_chunk,
            ..
        } = &mut *self.state;
        let (split, pos0, width) = (*split, *pos0, *width);
        let tp = tokens.len();
        let hidden = self.model.cfg.n_embd as usize;
        let rows = end - start;
        *max_chunk = (*max_chunk).max(rows);
        cache.dflash_taps = Some(DflashTapSink {
            layer_ids: draft.cfg.target_layer_ids.clone(),
            buf: e.uninit(rows * width)?,
            hidden,
            t: rows,
            base: 0,
            origin: 0,
        });
        let (logits, h_seed, hiddens) =
            self.model
                .prime_cache(e, &tokens[start..end], cache, tp - end)?;
        drop(h_seed);
        drop(hiddens);
        if split == Some(end) {
            *boundary = cache
                .snapshot(e)
                .ok()
                .map(|snap| crate::spec::SpecBoundaryCapture {
                    snap,
                    pos: pos0 + end,
                    logits: logits.clone(),
                    last_h: Vec::new(),
                    latent_tails: Vec::new(),
                });
            // Streaming ingestion can compact before the suffix ends. Keep
            // the capture's draft window until the worker exports its tail.
            dkv.set_pin(boundary.as_ref().map(|b| b.pos));
        }
        *final_logits = Some(logits);
        let taps = cache.dflash_taps.take().expect("prime tap sink missing");
        carry.chunk(rows, |op| {
            apply_tap_batch_op(
                e,
                draft,
                dkv,
                batch,
                Some(&taps.buf),
                width,
                op,
                oracle.as_deref_mut(),
            )
        })?;

        // Draft ingestion follows the trunk readback; complete it before a peer can
        // reuse shared model/engine scratch on this same stream.
        e.stream().synchronize()?;
        self.state.cursor += 1;
        Ok(crate::prime_walker::PrimeChunk {
            phase: "dflash-trunk-ingest",
            rows,
        })
    }

    fn finish(self) -> Result<Vec<f32>, crate::prime_walker::PrimeError> {
        let _numeric = self.model.enter_numeric();
        if self.remaining_chunks() != 0 {
            return Err("DFlash prime incomplete".into());
        }
        let Self {
            e,
            draft,
            dkv,
            state,
            mut oracle,
            ..
        } = self;
        state.carry.flush(|op| {
            apply_tap_batch_op(
                e,
                draft,
                dkv,
                &mut state.batch,
                None,
                state.width,
                op,
                oracle.as_deref_mut(),
            )
        })?;
        debug_assert_eq!(state.carry.next_position, state.pos0 + state.tokens.len());
        if crate::alloc_trace_on() {
            eprintln!(
                "[dflash-taps] base={} rows={} max_chunk_rows={} chunk_tap_bytes={} carry_bytes={} former_full_tap_bytes={}",
                state.pos0,
                state.tokens.len(),
                state.max_chunk,
                state.max_chunk * state.width * 4,
                state.carry.capacity * state.width * 4,
                state.tokens.len() * state.width * 4
            );
        }
        e.stream().synchronize()?;
        trace_allocation_phase(e, "draft-ingest-after")?;
        state
            .final_logits
            .take()
            .ok_or_else(|| "DFlash prime produced no logits".into())
    }
}

/// The trunk half of the DSpark-pool grow (`HybridModel::dspark_grow_session`): a fresh
/// `Cache::new` at `max_ctx`, the constructor the cold DFlash prime uses, holding `src`'s committed
/// state row for row: every full-attention layer's `[0, len)` K/V bytes and its length (a layer
/// allocated but never run, such as an MTP/NextN slot the trunk skips, keeps its 0 rows), the
/// recurrent conv/ssm planes, and the position. `src` is only read. K/V rows are flat
/// `[row][token bytes]` planes, so a row's bytes do not depend on the capacity. Refuses the shapes
/// whose rows below the position are not flat append-only history or whose planes this copy does
/// not carry (SWA rings, TP mirrors, latent planes), as `Cache::rewind_recurrent_from` does. Those
/// refusals come before the allocation; a layout found to differ after it drops the new cache. The
/// source is untouched either way.
fn grow_trunk_cache(
    e: &Engine,
    cfg: &memra_gguf::config::ModelConfig,
    src: &crate::cache::Cache,
    max_ctx: usize,
) -> Result<crate::cache::Cache, Box<dyn std::error::Error>> {
    src.ensure_usable("dspark grow source")?;
    if src.has_swa_ring() {
        return Err("SWA ring layers are not flat history".into());
    }
    if src.tp_kv.iter().any(Option::is_some)
        || src.glm5_tp_recur.iter().any(Option::is_some)
        || src.glm5_tp_latent_peer.iter().any(Option::is_some)
        || src.latent.iter().any(Option::is_some)
    {
        return Err("TP or latent planes are not carried by the grow".into());
    }
    if src.pos > max_ctx {
        return Err(format!("position {} exceeds the new cap {max_ctx}", src.pos).into());
    }
    let mut dst = crate::cache::Cache::new(e, cfg, max_ctx)?;
    let n = src.kv.len();
    if dst.kv.len() != n || dst.recur.len() != n || src.recur.len() != n {
        return Err("grow layer counts differ".into());
    }
    for il in 0..n {
        match (&src.kv[il], dst.kv[il].as_mut()) {
            (Some(s), Some(d)) => {
                if s.kv_dim_k != d.kv_dim_k
                    || s.kv_dim_v != d.kv_dim_v
                    || s.k_tok_bytes != d.k_tok_bytes
                    || s.v_tok_bytes != d.v_tok_bytes
                    || d.ring.is_some()
                {
                    return Err(format!("grow KV layout differs at layer {il}").into());
                }
                let len = s.len;
                if len > max_ctx {
                    return Err(format!("layer {il} holds {len} rows past the new cap").into());
                }
                if len > 0 {
                    e.copy_u8_into(&mut d.k, 0, &s.k, len * s.k_tok_bytes)?;
                    e.copy_u8_into(&mut d.v, 0, &s.v, len * s.v_tok_bytes)?;
                }
                d.len = len;
                e.set_i32_one(&mut d.len_d, len as i32)?;
            }
            (None, None) => {}
            _ => return Err(format!("grow KV kind differs at layer {il}").into()),
        }
        match (&src.recur[il], dst.recur[il].as_mut()) {
            (Some(s), Some(d)) => {
                if s.conv_state.len() != d.conv_state.len()
                    || s.ssm_state.len() != d.ssm_state.len()
                {
                    return Err(format!("grow recurrent layout differs at layer {il}").into());
                }
                e.copy_into(&mut d.conv_state, 0, &s.conv_state, s.conv_state.len())?;
                e.copy_into(&mut d.ssm_state, 0, &s.ssm_state, s.ssm_state.len())?;
            }
            (None, None) => {}
            _ => return Err(format!("grow recurrent kind differs at layer {il}").into()),
        }
    }
    dst.pos = src.pos;
    Ok(dst)
}

impl crate::hybrid::HybridModel {
    /// Serial serving prime shared by cold requests and restored/parked suffixes.
    /// One chunk sink plus one 256-row carry; the numeric chunk and batch grids
    /// are unchanged. Standalone generation entry points are outside this helper.
    #[allow(clippy::too_many_arguments)]
    fn prime_dflash_taps(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        cache: &mut crate::cache::Cache,
        dkv: &mut DflashKv,
        tokens: &[u32],
        split: Option<usize>,
        boundary: &mut Option<crate::spec::SpecBoundaryCapture>,
        oracle: Option<&mut DflashPrimeOracle>,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut state = DflashTapPrime::new(self, e, draft, tokens, cache.pos, split)?;
        let mut walker = DflashTapWalker {
            model: self,
            e,
            draft,
            cache,
            dkv,
            state: &mut state,
            boundary,
            oracle,
        };
        crate::prime_walker::advance_prime(&mut walker, false, crate::prime_walker::trace_chunk)?;
        crate::prime_walker::finish_prime(walker)
    }

    /// Turn-1 prime: trunk prefill with taps armed + chunked ctx ingest into the draft KV.
    /// Mirrors generate_spec_dspark's prime block exactly (chunk offsets via sink.base are
    /// handled inside prime_cache's tick loop; the 256-row ingest chunks match the bin arm).
    pub fn dspark_spec_session_new(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        prompt: &[u32],
        ctx_cap: usize,
        sampling: Option<crate::spec::SpecSampling>,
        capture: DsparkCapture,
    ) -> Result<DsparkSpecSession, crate::prime_walker::PrimeError> {
        let _numeric = self.enter_numeric();
        let mut state =
            Some(self.dspark_prime_start(e, draft, prompt, ctx_cap, sampling, capture)?);
        let mut walker = self.dspark_prime_walker(e, draft, &mut state);
        crate::prime_walker::advance_prime(&mut walker, false, crate::prime_walker::trace_chunk)?;
        crate::prime_walker::finish_prime(walker)
    }

    /// Cold setup owns all allocations before the first chunk. No sampling occurs here.
    pub fn dspark_prime_start(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        prompt: &[u32],
        ctx_cap: usize,
        sampling: Option<crate::spec::SpecSampling>,
        capture: DsparkCapture,
    ) -> Result<DsparkPrimeState, crate::prime_walker::PrimeError> {
        let _numeric = self.enter_numeric();
        use crate::cache::Cache;
        assert!(
            !self.uses_gemma_program(),
            "gemma4 targets use the assistant-drafter route; dspark is the qwen-hybrid arm"
        );
        // Penalized SAMPLED requests are IN scope (lane/dspark-penalized-sampled-20260821:
        // p-side penalties over the true per-state window, q the recorded proposal — the
        // accept walk's penalty arm). Penalties at temp==0 are IN scope too since
        // lane/dspark-greedy-penalised (2026-09-07): `greedy_penalized()` configs verify by
        // penalised argmax (`dspark_accept_greedy_penalized`) and draw their boundary token
        // through `greedy_penalized_boundary_token`; worker admission arms the class under
        // MEMRA_DSPARK_GREEDY_PENALTY and keeps it plain otherwise.
        let c = &draft.cfg;
        assert_eq!(
            self.cfg.n_embd as usize, c.hidden,
            "draft hidden must match target n_embd"
        );
        let b = c.block_size;
        // The dspark round is windowless: every position the session will ever hold must
        // fit the draft window. Clamp the session ctx to it and refuse prompts that
        // cannot take even one round — admission falls back to the plain path.
        // DFlash2 rounds implement the reference's symmetric sliding window
        // (sdpa_naive_w), so its sessions take the full ctx cap.
        let is_dflash2 = draft.dflash2.is_some();
        let max_ctx = if is_dflash2 {
            ctx_cap
        } else {
            ctx_cap.min(c.sliding_window)
        };
        if !dspark_spec_prompt_fits(prompt.len(), ctx_cap, b, c.sliding_window, is_dflash2) {
            let need = prompt.len().saturating_add(b).saturating_add(8);
            return Err(format!(
                "dspark session needs {need} ctx (prompt {} + block {b} + 8), cap {max_ctx}",
                prompt.len()
            )
            .into());
        }
        trace_allocation_phase(e, "target-kv-before")?;
        let cache = Cache::new(e, &self.cfg, max_ctx)?;
        trace_allocation_phase(e, "target-kv-after")?;
        let tp = prompt.len();
        let oracle = crate::alloc_trace_on().then(DflashPrimeOracle::default);
        let split = dspark_boundary_split(capture, tp, Engine::gdn_chunk_size())?;
        let boundary_capture: Option<crate::spec::SpecBoundaryCapture> = None;
        trace_allocation_phase(e, "draft-kv-before")?;
        let dkv = DflashKv::new(e, &draft.cfg, max_ctx)?;
        trace_allocation_phase(e, "draft-kv-after")?;

        let taps = DflashTapPrime::new(self, e, draft, prompt, cache.pos, split)?;
        Ok(DsparkPrimeState {
            taps,
            mode: DsparkPrimeMode::Cold {
                cache,
                dkv,
                max_ctx,
                sampling,
                capture,
                boundary_capture,
                oracle,
            },
        })
    }

    /// Bind immutable execution context only while advancing. The worker stores the
    /// owned state, never a self-referential borrow of its model or session.
    pub fn dspark_prime_walker<'a>(
        &'a self,
        e: &'a Engine,
        draft: &'a DflashDraft,
        state: &'a mut Option<DsparkPrimeState>,
    ) -> DsparkPrimeWalker<'a> {
        let _numeric = self.enter_numeric();
        DsparkPrimeWalker {
            model: self,
            e,
            draft,
            state,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_dspark_cold_prime(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        prompt: &[u32],
        cache: crate::cache::Cache,
        dkv: DflashKv,
        max_ctx: usize,
        sampling: Option<crate::spec::SpecSampling>,
        capture: DsparkCapture,
        boundary_capture: Option<crate::spec::SpecBoundaryCapture>,
        oracle: Option<DflashPrimeOracle>,
        logits: Vec<f32>,
    ) -> Result<DsparkSpecSession, crate::prime_walker::PrimeError> {
        let tp = prompt.len();
        // Boundary token: greedy argmax (byte contract) or the request's own filtered
        // draw through the session Philox stream (the frspec boundary composition) —
        // penalized over the prompt window when the request carries penalties.
        let mut sctr0 = 0u32;
        let pen_hist: Vec<u32> = match sampling.as_ref().filter(|s| s.pen_on()) {
            Some(sp) => crate::spec::pen_window_seed(&[], prompt, sp.penalty_last_n),
            None => Vec::new(),
        };
        let last = match sampling.as_ref().filter(|s| s.temp > 0.0) {
            Some(sp) => crate::spec::sample_boundary_token(
                e,
                &logits,
                sp,
                &pen_hist,
                &mut sctr0,
                "dspark-prime",
            )?,
            None => match sampling.as_ref().filter(|s| s.greedy_penalized()) {
                Some(sp) => {
                    crate::spec::greedy_penalized_boundary_token(e, &logits, sp, &pen_hist)?
                }
                None => crate::forward::argmax(&logits) as u32,
            },
        };
        // WHERE THE ENTRY IS CUT. Prompt-end is the shipped default and the only cut that
        // existed before memra#248: the draft plane derives from trunk hidden FEATURES, so
        // unlike MTP there is no way to rebuild it from a restored trunk prefix, and the
        // entry had to cover the whole prompt for the drafter half to be restorable at all.
        // The published draft TAIL is what lifted that (`export_tail(e, upto)` cuts the
        // drafter at any `upto <= len`), leaving one real constraint: the TRUNK snapshot is
        // taken at the cache's live fill, so an entry cut at `b` needs the walk to have
        // STOPPED at `b`. That is the split above.
        //
        // WHY IT MATTERS (darklanes, box13, 2026-09-05): a prompt-end entry carries the
        // template's live generation header, which the next turn re-renders, so turn N's
        // entry misses turn N+1 by a handful of tokens FOREVER — measured as
        // `insert probation (dspark-boundary): 13469 tokens` then `prompt=13528 cached=0
        // lcp=13468`, off by exactly one token every turn, and a 152,665-token shared prefix
        // re-primed from zero on the long shape. Cutting at the render-stable boundary is
        // what makes the entry a TRUE PREFIX of the next turn, which is the whole
        // precondition the strict-prefix restore (memra#252, now part of the one restore switch
        // `MEMRA_DSPARK_PREFIX_RESTORE`) waits on.
        //
        // Mandatory draft-KV allocation + ingest has already succeeded, so the optional
        // snapshot can no longer turn a session that would have fit into a draft-allocation
        // failure. Both arms capture before any speculative burst mutates the recurrent state.
        trace_allocation_phase(e, "prefix-snapshot-before")?;
        let prefix_capture = if boundary_capture.is_some() {
            boundary_capture
        } else if capture != DsparkCapture::Off {
            cache
                .snapshot(e)
                .ok()
                .map(|snap| crate::spec::SpecBoundaryCapture {
                    snap,
                    pos: tp,
                    logits: logits.clone(),
                    last_h: Vec::new(),
                    latent_tails: Vec::new(),
                })
        } else {
            None
        };
        trace_allocation_phase(e, "prefix-snapshot-after")?;
        if let Some(oracle) = oracle {
            oracle.finish(e, tp, &logits, prefix_capture.as_ref())?;
        }
        // Verify carries [anchor, drafts] = up to n_drafts+1 rows (harvest-dependent;
        // DSPARK-POSTMORTEM-20260820.md; family-keyed for DFlash2, else checkpoint
        // strategy census).
        let vt_cap = dspark_vt_cap(draft);
        let mut sess = DsparkSpecSession {
            cache,
            prefix_capture,
            dkv,
            last,
            ctx_len: tp,
            vt: vt_cap,
            rounds: 0,
            max_ctx,
            done: false,
            snapb: None,
            snapb_off: false,
            sampling,
            sctr: sctr0,
            uctr: 0,
            pen_hist,
            restored_boundary_pending: false,
            boundary: None,
        };
        sess.pin_capture();
        Ok(sess)
    }

    /// ADMISSION DEBT of this model's verify-graph pool, in bytes (lane/
    /// hermes-perf-fixes, 2026-08-23): the projected remaining growth the serve admission
    /// gate must reserve so sessions admitted while the pool is cold do not overcommit VRAM
    /// the pool will hold (it grows monotonically with no eviction by design — the pool's
    /// high-water is per-export and unknown until observed on the serving box; the 1.5 GiB
    /// SPEC_SHRINK_RESERVE never covered it). Projection contract and the self-measuring
    /// arithmetic live on [`crate::spec::dspark_vg_debt_projection`]; the observed bytes
    /// come from the device graph mem pool (`Engine::device_graph_mem_reserved`).
    ///
    /// CHARGED BY STRUCT, not by which route filled it (lane/graph-launch-guard-sweep-
    /// 20260831, fleet-peer refuted-read fix): the MTP spec route's verify-graph door
    /// (`MEMRA_SPEC_VERIFY_GRAPH`, family default for GDN+MoE) fills the SAME
    /// `dspark_vgraphs` pool with the same monotonic growth, and used to escape charging
    /// because the door check named only the dspark flags. 0 when EVERY door is closed
    /// (`MEMRA_DSPARK_VERIFY_GRAPH=0` and the MTP door off), frozen
    /// (`MEMRA_DSPARK_VG_MAX=0`), or the pool has not captured yet.
    pub fn dspark_vg_admission_debt(&self, e: &Engine) -> usize {
        let _numeric = self.enter_numeric();
        let dspark_door =
            crate::spec::dspark_verify_graph_serve_on() || crate::spec::dspark_verify_graph_on();
        let mtp_door =
            crate::spec::spec_verify_graph_env().unwrap_or_else(|| self.vgraph_family_default());
        if !dspark_door && !mtp_door {
            return 0;
        }
        let reserved = e.device_graph_mem_reserved();
        self.dspark_vgraphs
            .lock()
            .unwrap()
            .as_mut()
            .map(|g| g.admission_debt(reserved))
            .unwrap_or(0)
    }

    /// `dspark_vg_admission_debt` without recording the pool's observation (WP-B day 48 addendum B):
    /// what the physical gate's call later in the same admission returns, read first by the predictive
    /// seam under `MEMRA_ADMIT_PREDICT_VG_DEBT`, so that call is unchanged.
    pub fn dspark_vg_admission_debt_peek(&self, e: &Engine) -> usize {
        let _numeric = self.enter_numeric();
        let dspark_door =
            crate::spec::dspark_verify_graph_serve_on() || crate::spec::dspark_verify_graph_on();
        let mtp_door =
            crate::spec::spec_verify_graph_env().unwrap_or_else(|| self.vgraph_family_default());
        if !dspark_door && !mtp_door {
            return 0;
        }
        let reserved = e.device_graph_mem_reserved();
        self.dspark_vgraphs
            .lock()
            .unwrap()
            .as_ref()
            .map(|g| g.admission_debt_peek(reserved))
            .unwrap_or(0)
    }

    /// Re-arm a dspark session from a RESTORED trunk cache plus a published draft tail —
    /// the long-answer half of lane/dspark-draft-plane-20260827.
    ///
    /// WHY THIS EXISTS. `dspark_spec_session_new` must prime the full prompt, because the draft
    /// KV derives from trunk hidden FEATURES the prime produces as a side effect. A cache hit
    /// returns trunk K/V, not features, so before this a speculating request had to discard even
    /// a full-prompt hit and re-prefill (~10 s at 30k tokens). With the drafter's readable tail
    /// travelling on the entry, both halves are restorable and the discard is unnecessary.
    ///
    /// WHY IT IS EQUIVALENT TO A COLD PRIME, field by field:
    /// * `cache` — the caller's restored trunk cache, already at `prompt.len()` with recurrent
    ///   state, which is why only WHOLE-ENTRY hits are eligible (a GDN trunk cannot rebuild
    ///   recurrent state mid-sequence, so there is no LCP arm here — same restriction as the
    ///   cold path's full-prompt-only rule).
    /// * `dkv` — byte-copied from the tail into the SAME absolute rows, so rope positions and
    ///   every row the windowed SDPA can read are identical to what the prime produced.
    /// * `last` — drawn from the entry's boundary logits with the request's own sampler, the
    ///   same composition the cold path applies to its prime logits.
    /// * `pen_hist` / `sctr` / `uctr` — seeded exactly as a cold session's are: the penalty
    ///   window from this prompt, the Philox counters fresh, because randomness is
    ///   session-owned by the frspec continuity law and a restore is a NEW session.
    /// * `prefix_capture` — `None`: the entry this restored FROM already exists, so
    ///   republishing the same key would be dropped by the worker's dedupe anyway.
    ///
    /// Refuses (rather than asserting) whenever the rebuilt draft KV and the cache disagree, so
    /// a caller that gets `Err` simply cold-primes.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_spec_session_from_restored(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        cache: crate::cache::Cache,
        prompt: &[u32],
        // Draft KV ALREADY rebuilt from the entry's tail by the caller (`DflashKv::from_tail`)
        // while the prefix cache was borrowable. Taking the built KV rather than the tail is
        // what keeps the ~85 MB tail in the entry for other requests — `from_tail` copies OUT
        // of it, so no clone of the tail is ever needed.
        dkv: DflashKv,
        boundary_logits: &[f32],
        sampling: Option<crate::spec::SpecSampling>,
        ctx_cap: usize,
    ) -> Result<DsparkSpecSession, Box<dyn std::error::Error>> {
        let _numeric = self.enter_numeric();
        assert!(
            !self.uses_gemma_program(),
            "gemma4 targets use the assistant-drafter route; dspark is the qwen-hybrid arm"
        );
        // Greedy-penalised configs are in scope (lane/dspark-greedy-penalised): the restored
        // boundary token and every verify row take the penalised argmax.
        let c = &draft.cfg;
        let b = c.block_size;
        let is_dflash2 = draft.dflash2.is_some();
        let max_ctx = if is_dflash2 {
            ctx_cap
        } else {
            ctx_cap.min(c.sliding_window)
        };
        let tp = prompt.len();
        if !dspark_spec_prompt_fits(tp, ctx_cap, b, c.sliding_window, is_dflash2) {
            return Err(format!("restored dspark session does not fit ctx {max_ctx}").into());
        }
        if cache.pos != tp {
            return Err(format!(
                "restored dspark session needs a whole-entry trunk cache: cache.pos {} != \
                 prompt {tp}",
                cache.pos
            )
            .into());
        }
        if dkv.len != tp {
            return Err(format!("restored draft KV len {} != prompt {tp}", dkv.len).into());
        }
        if dkv.cap != max_ctx {
            return Err(
                format!("restored draft KV cap {} != session ctx {max_ctx}", dkv.cap).into(),
            );
        }
        if boundary_logits.is_empty() {
            return Err("restored dspark session needs the entry's boundary logits".into());
        }
        let mut sctr0 = 0u32;
        let pen_hist: Vec<u32> = match sampling.as_ref().filter(|s| s.pen_on()) {
            Some(sp) => crate::spec::pen_window_seed(&[], prompt, sp.penalty_last_n),
            None => Vec::new(),
        };
        let last = match sampling.as_ref().filter(|s| s.temp > 0.0) {
            Some(sp) => crate::spec::sample_boundary_token(
                e,
                boundary_logits,
                sp,
                &pen_hist,
                &mut sctr0,
                "dspark-restore",
            )?,
            None => match sampling.as_ref().filter(|s| s.greedy_penalized()) {
                Some(sp) => {
                    crate::spec::greedy_penalized_boundary_token(e, boundary_logits, sp, &pen_hist)?
                }
                None => crate::forward::argmax(boundary_logits) as u32,
            },
        };
        let vt_cap = dspark_vt_cap(draft);
        Ok(DsparkSpecSession {
            cache,
            prefix_capture: None,
            dkv,
            last,
            ctx_len: tp,
            vt: vt_cap,
            rounds: 0,
            max_ctx,
            done: false,
            snapb: None,
            snapb_off: false,
            sampling,
            sctr: sctr0,
            uctr: 0,
            pen_hist,
            restored_boundary_pending: true,
            boundary: None,
        })
    }

    /// MULTI-TURN RESUME (lane/dflash2-session-reuse, 2026-08-25): continue a parked
    /// dspark session with the next turn's suffix — the dspark twin of the MTP pool
    /// resume. Trunk rows for the committed stream are already resident in `cache` and
    /// their ctx features in `dkv`, so turn N+1 primes ONLY its delta instead of
    /// re-priming the whole conversation (the route previously served every turn cold —
    /// a full-prompt prime whose cost grows with the conversation).
    ///
    /// EXACTNESS. The suffix prime is the same session-continuation `prime_cache` the
    /// serve path uses for split prompts and LCP restores (chunk N+1 attends chunk N's
    /// resident KV); the tap sink collects the suffix rows prompt-relative and the dkv
    /// ingest lands them at their absolute positions, exactly as the burst's per-round
    /// keep-ingest does. The boundary token re-derives as the cold prime does: greedy
    /// argmax of the suffix's last row, or the request's filtered draw through the
    /// SESSION's own Philox stream (`sctr` continues — the frspec session-continuity
    /// law), penalized over the session+suffix window. A resumed stream is therefore
    /// byte-identical to the stream a cold prime of the full concatenation produces —
    /// the verify arbitrates every committed token either way.
    ///
    /// EOS in the committed history is fine (a finished turn parks with EOS committed;
    /// the new user turn continues past it) — `done` resets here. Callers must pass a
    /// NON-EMPTY suffix for a `done` session (an empty-suffix continuation of a finished
    /// stream would re-emit from a terminal state); the worker's probe enforces it.
    pub fn dspark_spec_session_resume(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        sess: &mut DsparkSpecSession,
        suffix: &[u32],
        capture: DsparkCapture,
    ) -> Result<(), crate::prime_walker::PrimeError> {
        let _numeric = self.enter_numeric();
        let split = self.validate_dspark_resume(draft, sess, suffix, capture)?;
        let logits = self.prime_dflash_taps(
            e,
            draft,
            &mut sess.cache,
            &mut sess.dkv,
            suffix,
            split,
            &mut sess.prefix_capture,
            None,
        )?;
        self.finish_dspark_resume_prime(e, sess, suffix, logits)
    }

    pub fn dspark_prime_resume_start(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        sess: DsparkSpecSession,
        suffix: &[u32],
        capture: DsparkCapture,
    ) -> Result<DsparkPrimeState, crate::prime_walker::PrimeError> {
        let _numeric = self.enter_numeric();
        let split = self.validate_dspark_resume(draft, &sess, suffix, capture)?;
        let taps = DflashTapPrime::new(self, e, draft, suffix, sess.cache.pos, split)?;
        Ok(DsparkPrimeState {
            taps,
            mode: DsparkPrimeMode::Resume(sess),
        })
    }

    /// THE DSPARK-POOL GROW (memra#1093). A rewound parked session (`rewind_to_boundary`) holds
    /// the state a cold prime of its first `g` tokens leaves, in planes allocated for the cap of
    /// the request that primed it. A later turn's cap is often larger (an agentic client sends
    /// the same `max_tokens` on a prompt that grows every turn), and the session could not be
    /// seated for it. This reallocates the session at that request's cold allocation, the
    /// `max_ctx` `dspark_prime_start` would give it, and carries the state over unchanged:
    /// * trunk: a fresh `Cache::new` at `max_ctx` (the cold prime's constructor) holding every
    ///   full-attention layer's `[0, len)` K/V bytes and the recurrent conv/ssm planes
    ///   (`grow_trunk_cache`); the old cache is dropped after the copies finish;
    /// * drafter: its cap raised to `max_ctx`, its planes to the cold size when that is larger
    ///   (`DflashKv::grow_cap`).
    ///
    /// The batched-snapshot tables point at the old recurrent planes, so they are dropped and
    /// rebuilt at the first round, as on a cold session. Every value a later round reads is the
    /// one it read before the grow, so the session is still the cold prime's state at `g`, now
    /// with the allocation a cold prime of the new request has. Returns the previous allocation
    /// when it grew, `None` when the allocation already covers `ctx_cap`. Refusals and a failed
    /// trunk allocation or copy leave the session unchanged; a failed drafter grow leaves the
    /// trunk grown and the session usable at its old drafter cap, which the caller's seat refuses.
    pub fn dspark_grow_session(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        sess: &mut DsparkSpecSession,
        ctx_cap: usize,
    ) -> Result<Option<usize>, String> {
        let _numeric = self.enter_numeric();
        let max_ctx = if draft.dflash2.is_some() {
            ctx_cap
        } else {
            ctx_cap.min(draft.cfg.sliding_window)
        };
        let before = sess.alloc_ctx();
        if before >= max_ctx {
            return Ok(None);
        }
        if sess.prefix_capture.is_some() {
            return Err("a capture is still pending publication".into());
        }
        if sess.cache.max_ctx < max_ctx {
            let grown = grow_trunk_cache(e, &self.cfg, &sess.cache, max_ctx)
                .map_err(|err| format!("trunk grow to {max_ctx} rows failed: {err}"))?;
            // The old planes are the copies' source: finish them before the old cache drops.
            e.stream().synchronize().map_err(|err| err.to_string())?;
            sess.cache = grown;
            sess.snapb = None;
            sess.snapb_off = false;
        }
        sess.dkv
            .grow_cap(e, &draft.cfg, max_ctx)
            .map_err(|err| format!("drafter grow to {max_ctx} rows failed: {err}"))?;
        e.stream().synchronize().map_err(|err| err.to_string())?;
        Ok(Some(before))
    }

    fn validate_dspark_resume(
        &self,
        draft: &DflashDraft,
        sess: &DsparkSpecSession,
        suffix: &[u32],
        capture: DsparkCapture,
    ) -> Result<Option<usize>, crate::prime_walker::PrimeError> {
        let c = &draft.cfg;
        let b = c.block_size;
        let pos0 = sess.cache.pos;
        debug_assert_eq!(
            sess.ctx_len, pos0,
            "dspark resume: draft KV rows != trunk cache rows"
        );
        if suffix.is_empty() {
            return Err(
                "dspark resume needs a non-empty suffix (worker probe owns the \
                        empty-suffix exact-continuation case)"
                    .into(),
            );
        }
        // SHORT-SUFFIX FLOOR (incident 2026-08-25, box10 crash loop). The suffix prime goes
        // through `prime_cache`, which asserts `T >= PRIME_MIN_T` — the batched prefill arm
        // has no tokenwise twin that also fills the DFlash tap sink. A resumed turn shorter
        // than that floor (the watchdog's "Say OK." class, and any brief agent follow-up)
        // therefore PANICKED the GPU worker, which exits 70 and takes every session on the
        // box with it: 20 panics and ~5 minutes of 502s on box10 before MEMRA_REUSE_POOL=0
        // stopped it. The worker probe declines these before it ever gets here (its own
        // guard is the one that keeps the request on the cold path, which is exactly the
        // pre-lane behavior); this is the engine-side backstop so no future caller can
        // reintroduce the panic, and it is a refusal rather than an assert because a
        // too-short turn is ordinary traffic, not a bug.
        if suffix.len() < crate::hybrid_forward::PRIME_MIN_T {
            return Err(format!(
                "dspark resume suffix {} < PRIME_MIN_T {} (prime_cache has no tokenwise \
                 tap-filling twin); serve this turn cold",
                suffix.len(),
                crate::hybrid_forward::PRIME_MIN_T
            )
            .into());
        }
        let need = pos0
            .saturating_add(suffix.len())
            .saturating_add(b)
            .saturating_add(8);
        if need > sess.max_ctx {
            return Err(format!(
                "dspark resume needs {need} ctx (resident {pos0} + suffix {} + block {b} + 8), \
                 cap {}",
                suffix.len(),
                sess.max_ctx
            )
            .into());
        }
        let tp = suffix.len();
        // Keep the same suffix-local chunk grid and capture guards as the old
        // whole-suffix path; the carry's ingestion positions start at pos0.
        dspark_resume_split(capture, pos0, tp, Engine::gdn_chunk_size())
    }

    fn finish_dspark_resume_prime(
        &self,
        e: &Engine,
        sess: &mut DsparkSpecSession,
        suffix: &[u32],
        logits: Vec<f32>,
    ) -> Result<(), crate::prime_walker::PrimeError> {
        let tp = suffix.len();
        let sp_pen = sess.sampling.filter(|s| s.pen_on());
        if let Some(sp) = sp_pen.as_ref() {
            sess.pen_hist = crate::spec::pen_window_seed(&sess.pen_hist, suffix, sp.penalty_last_n);
        }
        if std::mem::take(&mut sess.restored_boundary_pending) {
            // The provisional draw from the entry's logits is superseded by this one.
            sess.sctr = 0;
        }
        let last = match sess.sampling.filter(|s| s.temp > 0.0) {
            Some(sp) => crate::spec::sample_boundary_token(
                e,
                &logits,
                &sp,
                &sess.pen_hist,
                &mut sess.sctr,
                "dspark-resume",
            )?,
            None => match sess.sampling.filter(|s| s.greedy_penalized()) {
                Some(sp) => {
                    crate::spec::greedy_penalized_boundary_token(e, &logits, &sp, &sess.pen_hist)?
                }
                None => crate::forward::argmax(&logits) as u32,
            },
        };
        sess.ctx_len += tp;
        sess.last = last;
        sess.done = false;
        Ok(())
    }

    /// One scheduler burst: dspark rounds until >= `burst_target` tokens are committed,
    /// EOS lands, or the ctx cap is reached. `request_room` is the request's remaining
    /// public budget, which may be larger than the per-tick scheduler quantum. Returns
    /// (tokens, drafted, accepted) for this burst — mid-request quantum overshoot stays
    /// public, while only the true request boundary clamps the committed cache prefix.
    pub fn dspark_spec_session_burst(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        sess: &mut DsparkSpecSession,
        burst_target: usize,
        request_room: usize,
        eos: &[u32],
    ) -> Result<(Vec<u32>, usize, usize), Box<dyn std::error::Error>> {
        let _numeric = self.enter_numeric();
        self.dspark_spec_session_burst_inner(e, draft, sess, burst_target, request_room, eos, None)
    }

    /// [`dspark_spec_session_burst`] with the ROUND-CADENCE commit hook — the dspark twin of
    /// `glm5_spec_session_burst_streamed` (lane/dspark-first-token-eager, memra#249 lever 22b).
    ///
    /// WHY IT EXISTS. This route emitted at BURST cadence, and its own call site said so:
    /// "per-burst cadence v1; the qwen round-cadence on_commit is a later increment". Under
    /// burst cadence the first `Event::Token` of a request waits for the WHOLE first burst
    /// (`MEMRA_SPEC_BURST`, default 32 tokens) even though the prime's own boundary token was
    /// known before the burst started, and every round after it sat on committed tokens until
    /// the burst returned.
    ///
    /// `on_commit` receives every newly committed token exactly once, in order, as the round
    /// that committed it ends — the anchor and that round's accepted drafts together on round
    /// one, each later round's accepted drafts plus bonus after it. Slices are disjoint and
    /// concatenate to the returned vector.
    ///
    /// NUMERIC CLASS: none. The tokens handed to the hook are the same `out` vector in the
    /// same order, and the hook fires only after the round's fallible work (commit/rollback
    /// and the draft ingest) has already succeeded. Only event timing moves. The loop reads
    /// one thing back: the hook's continue-verdict, `false` once the request's stream has
    /// ended (memra#1207), which ends the burst at that round boundary, the exit a reached
    /// `burst_target` takes.
    #[allow(clippy::too_many_arguments)] // allow: the burst's own arity plus the commit hook
    pub fn dspark_spec_session_burst_streamed(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        sess: &mut DsparkSpecSession,
        burst_target: usize,
        request_room: usize,
        eos: &[u32],
        on_commit: crate::glm_spec::CommitHook<'_>,
    ) -> Result<(Vec<u32>, usize, usize), Box<dyn std::error::Error>> {
        let _numeric = self.enter_numeric();
        self.dspark_spec_session_burst_inner(
            e,
            draft,
            sess,
            burst_target,
            request_room,
            eos,
            Some(on_commit),
        )
    }

    #[allow(clippy::too_many_arguments)] // allow: the burst's own arity plus one optional hook
    fn dspark_spec_session_burst_inner(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        sess: &mut DsparkSpecSession,
        burst_target: usize,
        request_room: usize,
        eos: &[u32],
        on_commit: Option<crate::glm_spec::CommitHook<'_>>,
    ) -> Result<(Vec<u32>, usize, usize), Box<dyn std::error::Error>> {
        let mut burst =
            self.dspark_burst_begin(e, draft, sess, burst_target, request_room, eos, on_commit)?;
        // Slice 3/4c SERVE ENGAGEMENT: see `dspark_burst_vg_engage`. The guard spans the burst:
        // the slab stash is live verify -> commit inside each round, and the worker drives
        // bursts from one scheduler thread, so sessions interleave at burst boundaries only
        // (or, in a pooled cohort, inside ONE driver that holds this same guard).
        let mut vg_guard = self.dspark_vgraphs.lock().unwrap();
        self.dspark_burst_vg_engage(e, sess, &burst, &mut vg_guard)?;
        let vgraphs: &mut Option<crate::spec::DsparkVerifyGraphs> = &mut vg_guard;
        while burst.live(sess) {
            let Some(mut prep) =
                self.dspark_round_prepare(e, draft, sess, &burst, vgraphs, false)?
            else {
                break;
            };
            let verified = self.dspark_round_verify(e, sess, &burst, &mut prep, vgraphs)?;
            self.dspark_round_finish(e, draft, sess, &mut burst, prep, verified, vgraphs)?;
        }
        self.dspark_burst_end(e, burst)
    }

    /// The burst prologue: the fixed per-burst inputs every round reads (harvest convention,
    /// verify-window policy, sampling arms, resident embed) and the burst's running totals.
    #[allow(clippy::too_many_arguments)] // allow: the serial burst's own arity
    fn dspark_burst_begin<'m, 'h>(
        &'m self,
        e: &Engine,
        draft: &DflashDraft,
        sess: &DsparkSpecSession,
        burst_target: usize,
        request_room: usize,
        eos: &[u32],
        on_commit: Option<crate::glm_spec::CommitHook<'h>>,
    ) -> Result<DsparkBurst<'m, 'h>, Box<dyn std::error::Error>> {
        let trace_first = sess.rounds == 0;
        if trace_first {
            trace_allocation_phase(e, "first-burst-before")?;
        }
        let n_embd = self.cfg.n_embd as usize;
        let c = &draft.cfg;
        let b = c.block_size;
        let n_taps = c.target_layer_ids.len();
        let n_vocab = self.output.out_features();
        // Harvest convention (DSPARK-POSTMORTEM-20260820.md) — identical to the bin arm
        // (family-keyed for DFlash2, else checkpoint strategy census; owner-ratified
        // flip 2026-08-20).
        let harvest = DsparkHarvest::for_draft(draft);
        let nd = harvest.n_drafts(b);
        let r0 = harvest.first_row();
        let vt_cap: usize = std::env::var("MEMRA_DFLASH_VERIFY_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(nd + 1)
            .clamp(2, nd + 1);
        let adapt = std::env::var("MEMRA_DFLASH_ADAPT").as_deref() != Ok("0");
        // Verify-window policy: identical to the standalone arm (confidence-slot tau=.5
        // with an accept-rate head, confidence cumprod tau=.25 with DFlash2 selector-q,
        // else reactive ladder or fixed window under ADAPT=0).
        let vt_policy = DsparkVtPolicy::resolve_for_profile(
            draft.confidence.is_some(),
            draft.dflash2.is_some(),
            e.hardware_profile().engine.dflash2_verify_window,
        );
        let head_confidence = vt_policy.is_confidence() && draft.confidence.is_some();
        if vt_policy.is_confidence() {
            assert!(
                draft.confidence.is_some() || draft.dflash2.is_some(),
                "MEMRA_DSPARK_VT={vt_policy:?} needs a checkpoint with an accept-rate \
                 head or a DFlash2 candidate selector"
            );
        }
        // SAMPLED ADMISSION (T>0): session-fixed config; counters live on the session so
        // randomness never repeats across bursts. None/temp==0 = the greedy route.
        let sp_on: Option<crate::spec::SpecSampling> = sess.sampling.filter(|s| s.temp > 0.0);
        // GREEDY + PENALTIES (lane/dspark-greedy-penalised): greedy proposals, logits verify,
        // penalised-argmax accept. `pen_on` keys the session window for both penalised arms.
        let sp_gp: Option<crate::spec::SpecSampling> =
            sess.sampling.filter(|s| s.greedy_penalized());
        let pen_on = sp_on.as_ref().is_some_and(|s| s.pen_on()) || sp_gp.is_some();
        let out: Vec<u32> = Vec::with_capacity(burst_target + b);
        // Engine-bundle slice 2: identical to the standalone arm; only external
        // confidence-head policies read back hidden rows pre-verify.
        let defer_rb = !head_confidence;
        let (embd_qt, embd_rb) = self.embd.qt_and_row_bytes(n_embd);
        let embd_gpu = if !defer_rb || crate::spec::spec_host_embd() {
            None
        } else {
            Some(
                self.embd_gpu
                    .get_or_init(|| e.upload_u8(&self.embd.raw).expect("embed table upload")),
            )
        };
        Ok(DsparkBurst {
            trace_first,
            n_embd,
            n_taps,
            n_vocab,
            nd,
            r0,
            vt_cap,
            adapt,
            vt_policy,
            sp_on,
            sp_gp,
            pen_on,
            embd_qt,
            embd_rb,
            embd_gpu,
            burst_target,
            request_room,
            eos: eos.to_vec(),
            out,
            // sse-cadence flush cursor: everything in out[..flushed] has been handed to
            // on_commit.
            flushed: 0,
            drafted: 0,
            accepted_n: 0,
            on_commit,
            keep_going: true,
        })
    }

    /// Slice 3/4c SERVE ENGAGEMENT (graphs-serve lane; DSF-ROUNDCOST §9.3 -> §10): the
    /// verify-graph pool lives on the MODEL (`dspark_vgraphs`, one per process) and its
    /// keys — (segment, vt) and (vt, rung, hi) — carry NOTHING session-scoped, so ANY
    /// session whose round matches a key replays the same capture (this is the
    /// cache-reuse-pool the old bin-arm-only note asked for). Sharing is sound because
    /// every per-session-varying address the captured bodies touch is indirect or
    /// ctx-owned: conv/ssm state resolves through the per-verify refreshed pointer table
    /// (refresh_tables, read at replay by the packed conv and scan kernels: the slice-3
    /// parity/lifetime law; a baked address is the known 12/12-divergence class), the
    /// ckpt stash is a ctx-owned slab the packed kernels write as their snapshot target, kv
    /// bases through fa_table, residual/pos/tap through ctx-owned staging rewritten
    /// every round; per-row t_kv derives in-kernel from pos_seq, and the per-round
    /// host bookkeeping (parity swap, len bump) runs on THIS session's cache.
    /// DEFAULT ON on the serve route since the v0.103 train (owner-ratified
    /// 2026-08-22, §10 re-gate at flip): MEMRA_DSPARK_VERIFY_GRAPH=0 is the
    /// kill-switch that keeps this None — the eager walk, byte-identical (the
    /// kill-switch arm of the serve battery). The bin arm keeps its own opt-in.
    fn dspark_burst_vg_engage(
        &self,
        e: &Engine,
        sess: &DsparkSpecSession,
        burst: &DsparkBurst<'_, '_>,
        vg: &mut Option<crate::spec::DsparkVerifyGraphs>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if vg.is_none() && burst.embd_gpu.is_some() && crate::spec::dspark_verify_graph_serve_on() {
            *vg = crate::spec::DsparkVerifyGraphs::new(e, &sess.cache, burst.vt_cap, burst.n_embd)?;
            if vg.is_some() {
                // Engagement receipt (the §8 dead-arm lesson): prove the door is LIVE on
                // the serve surface — S6b banked the tip server carrying zero door strings.
                eprintln!("[dspark-vg] serve pool ENGAGED (vt_cap={})", burst.vt_cap);
            }
        }
        Ok(())
    }

    /// One round up to the verify boundary: the room guard, the draft block forward, the
    /// family/sampling-keyed proposal, the verify-window size, the snapshot and the armed
    /// tap sink. `None` = the round does not fit the session's context (the session is now
    /// done; nothing ran). `local_taps` gives the round its own tap buffer instead of the
    /// model pool's per-vt one (a pooled cohort holds several rounds' sinks at once; the
    /// buffer is fully rewritten by the verify, so the choice moves no byte).
    fn dspark_round_prepare(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        sess: &mut DsparkSpecSession,
        burst: &DsparkBurst<'_, '_>,
        vgraphs: &mut Option<crate::spec::DsparkVerifyGraphs>,
        local_taps: bool,
    ) -> Result<Option<DsparkRoundPrep>, Box<dyn std::error::Error>> {
        use crate::cache::DflashTapSink;
        let (n_embd, nd, r0, n_vocab) = (burst.n_embd, burst.nd, burst.r0, burst.n_vocab);
        let c = &draft.cfg;
        let b = c.block_size;
        let vt_policy = burst.vt_policy;
        let start = sess.cache.pos;
        if start + nd + 1 > sess.max_ctx {
            sess.done = true;
            return Ok(None);
        }
        sess.rounds += 1;
        // A round committed from this boundary: a later resume (a pool continuation) keeps
        // its counter.
        sess.restored_boundary_pending = false;
        let mut vt = sess.vt;
        // ---- draft: block = [last, MASK x b-1] (identical to the bin arm) ----
        // RAII: a `?` exit restores the pre-scope value instead of latching exact
        // ON engine-wide across every later request (hermes finding, fixed
        // 2026-08-23 — this burst had several `?`s between the manual true/false).
        let exact_scope = e.exact_scope(true);
        let mut block: Vec<u32> = vec![c.mask_token_id; b];
        block[0] = sess.last;
        let noise = e.htod(&self.embd.try_gather(n_embd, &block)?)?;
        let pos_block: Vec<i32> = ((start as i32)..(start + b) as i32).collect();
        let dh = draft.forward_round(e, &mut sess.dkv, &noise, &pos_block)?;
        // Harvest: logits over rows r0..r0+nd (see the bin arm / the postmortem).
        let mut rows = e.uninit(nd * n_embd)?;
        {
            let dv = e.view(&dh, b * n_embd);
            let src = dv.slice(r0 * n_embd..(r0 + nd) * n_embd);
            e.copy_view_into(&mut rows, 0, &src, nd * n_embd)?;
        }
        // TRIMMED DRAFT HEAD (lane/dflash2-head-trim, 2026-08-25): DFlash2 family
        // only — the selector consumes (value, candidate-id) pairs, so a d2t remap
        // after top-k restores true ids; the markov/chain arms argmax dl columns
        // into token ids DIRECTLY and must keep the full head. Reuses the FR-Spec
        // self-trim the load path builds on the MTP struct (MEMRA_FRSPEC_TRIM):
        // gathered rows of the target's own head, zero requant. Verify stays
        // full-vocab, so the trim moves draft acceptance only, never output.
        let trim = if draft.dflash2.is_some() {
            self.mtp
                .as_ref()
                .filter(|m| m.d2t_from_target_head)
                .and_then(|m| m.shared_head_head.as_ref().zip(m.d2t.as_ref()))
                // MEMRA_MTP_SKIP stub: the same target-head trimmed rows, parked in
                // `dflash_trim` because the embedded MTP block was skipped (hybrid.rs;
                // rows are target-head by construction; the loader refuses otherwise).
                .or_else(|| self.dflash_trim.as_ref().map(|t| (&t.head, &t.d2t)))
                .filter(|(_, d2t)| !d2t.is_empty())
        } else {
            None
        };
        let (dl_head, dl_vocab) = match trim {
            Some((head, d2t)) => (head, d2t.len()),
            None => (&self.output, n_vocab),
        };
        let trim_d2t = trim.map(|(_, d2t)| d2t.as_slice());
        let mut dl = e.matmul(dl_head, &rows, nd)?;
        // Family/sampling-keyed proposal — identical to the bin arm (see there for
        // the program law: sampled records the true q, DFlash2 rides the selector,
        // the markov/plain greedy chain keeps the slice-2 deferral). Confidence
        // policy: stash markov prev-token embeddings d2d during the chain, one host
        // readback after — identical to the bin arm.
        let head_confidence = vt_policy.is_confidence() && draft.confidence.is_some();
        let selector_confidence =
            vt_policy.is_confidence() && draft.confidence.is_none() && draft.dflash2.is_some();
        let want_conf_emb =
            head_confidence && draft.confidence.as_ref().is_some_and(|ch| ch.with_markov);
        let mut conf_emb: Option<CudaSlice<f32>> = match (&draft.markov, want_conf_emb) {
            (Some(mk), true) => Some(e.uninit(nd * mk.rank)?),
            (None, true) => unreachable!(
                "with_markov confidence head without a markov table — the loader forbids it"
            ),
            _ => None,
        };
        let mut cand: Vec<u32> = Vec::with_capacity(nd + 1);
        let mut prop: Option<DsparkDraftSample> = None;
        let mut chain_dev: Option<CudaSlice<u32>> = None;
        let mut selector_probs: Option<Vec<f32>> = None;
        // Slice 2: arm choice read before the chain readback (see the bin arm; the
        // serve arm has no CKPT_GATE oracle — the bin arm carries it).
        let ckpt_on = std::env::var("MEMRA_DSPARK_CKPT").as_deref() != Ok("0");
        let mut deferred = false;
        if let Some(sp) = burst.sp_on.as_ref() {
            // SAMPLED proposal (family-keyed; identical to the bin arm).
            let (tail, ds) = draft.dspark_propose_sampled(
                e,
                &mut dl,
                &rows,
                nd,
                dl_vocab,
                sess.last,
                sp,
                &mut sess.sctr,
                &mut sess.uctr,
                conf_emb.as_mut(),
                trim_d2t,
            )?;
            drop(exact_scope);
            cand.push(sess.last);
            cand.extend_from_slice(&tail);
            if selector_confidence
                && let DsparkDraftSample::Selector {
                    ref q_rows, top_k, ..
                } = ds
            {
                selector_probs = Some(dflash2_sampled_max_probs(q_rows, nd, top_k));
            }
            prop = Some(ds);
        } else if draft.dflash2.is_some() {
            // DFlash2: candidate path selector replaces the markov chain
            // (identical to the bin arm).
            let (path, q_chosen) =
                draft.dflash2_propose_greedy_q(e, &dl, &rows, nd, dl_vocab, sess.last, trim_d2t)?;
            drop(exact_scope);
            cand.push(sess.last);
            cand.extend_from_slice(&path);
            if selector_confidence {
                selector_probs = Some(q_chosen);
            }
        } else {
            let mut chain_d = e.stream().alloc_zeros::<u32>(nd + 1)?;
            if let Some(mk) = &draft.markov {
                e.set_u32_one(&mut chain_d, sess.last)?;
                for k in 0..nd {
                    let mut f = e.uninit(mk.rank)?;
                    e.gather_row_bf16(&mk.w1_bf16, &chain_d, k, &mut f, mk.rank)?;
                    if let Some(ce) = conf_emb.as_mut() {
                        let fv = e.view(&f, mk.rank);
                        e.copy_view_into(ce, k * mk.rank, &fv, mk.rank)?;
                    }
                    let bias = e.matmul(&mk.w2, &f, 1)?;
                    e.add_row_inplace(&mut dl, &bias, n_vocab, k * n_vocab)?;
                    e.argmax_token_device_col(&dl, k, n_vocab, &mut chain_d, k + 1)?;
                }
            } else {
                if want_conf_emb {
                    // chain_d[0] must carry the anchor — slot 0's prev token.
                    e.set_u32_one(&mut chain_d, sess.last)?;
                }
                for i in 0..nd {
                    if let (Some(ce), Some(mk)) = (conf_emb.as_mut(), &draft.markov) {
                        let mut f = e.uninit(mk.rank)?;
                        e.gather_row_bf16(&mk.w1_bf16, &chain_d, i, &mut f, mk.rank)?;
                        let fv = e.view(&f, mk.rank);
                        e.copy_view_into(ce, i * mk.rank, &fv, mk.rank)?;
                    }
                    e.argmax_token_device_col(&dl, i, n_vocab, &mut chain_d, i + 1)?;
                }
            }
            drop(exact_scope);
            // The deferred (device-chain, argmax-only) verify has no logits to penalise.
            deferred = burst.embd_gpu.is_some() && ckpt_on && burst.sp_gp.is_none();
            chain_dev = Some(chain_d);
        }
        // ---- confidence window: size THIS round's verify from head or selector-q ----
        if head_confidence {
            let ch = draft.confidence.as_ref().expect("asserted at burst entry");
            let (rows_h, emb_h) = match conf_emb.as_ref() {
                Some(ce) => {
                    let (a, b2) = e.dtoh_pair(&rows, ce)?;
                    (a, Some(b2))
                }
                None => (e.dtoh(&rows)?, None),
            };
            let rank = draft.markov.as_ref().map(|m| m.rank).unwrap_or(0);
            let mut raws = Vec::with_capacity(nd);
            for k in 0..nd {
                let hrow = &rows_h[k * n_embd..(k + 1) * n_embd];
                let emb = emb_h.as_ref().map(|eh| &eh[k * rank..(k + 1) * rank]);
                raws.push(ch.raw_score(hrow, emb));
            }
            vt = vt_policy
                .size_window(&raws, burst.vt_cap)
                .expect("confidence policies always size the window");
        } else if let Some(probs) = selector_probs.as_deref() {
            vt = vt_policy
                .size_window_probs(probs, burst.vt_cap)
                .expect("confidence policies always size the window");
        }
        // Non-deferred greedy chain readback (the sampled and DFlash2 proposals
        // built `cand` at the walk; deferred rounds build it after the merged
        // readback — bytes identical, chain_d written before either sync).
        if let Some(chain_d) = chain_dev.as_ref()
            && !deferred
        {
            let chain = e.dtoh_u32(chain_d)?;
            cand.push(sess.last);
            cand.extend_from_slice(&chain[1..]);
        }

        // ---- snapshot, then verify t=vt (ckpt stash default; oracle arms kept) ----
        // Slice 1: batched snap (see DsparkSnapBatch) with the legacy per-layer
        // snapshot as the kill-switch / non-uniform fallback.
        let mut snap_legacy: Option<crate::cache::CacheSnapshot> = None;
        if !sess.snapb_off && sess.snapb.is_none() {
            sess.snapb = DsparkSnapBatch::new(e, &sess.cache)?;
            sess.snapb_off = sess.snapb.is_none();
        } else if let Some(sb) = sess.snapb.as_mut() {
            sb.refresh(e, &sess.cache)?;
        }
        if sess.snapb.is_none() {
            snap_legacy = Some(sess.cache.snapshot(e)?);
        }
        // Slice 3: the tap-sink buffer is persistent per vt in the graphs ctx
        // (captured segments bake its address — a per-round alloc here would make
        // every session's replayed tap copies write freed memory); fully rewritten
        // by every verify, so pool ownership changes no bytes. A pooled cohort's rounds
        // (`local_taps`) hold several sinks at once, so each owns its buffer; they never
        // take the deferred graphed verify, the only arm that bakes the address.
        debug_assert!(
            !(local_taps && deferred),
            "a round-owned tap buffer cannot ride the captured verify graphs"
        );
        let pool_buf = if local_taps {
            None
        } else {
            vgraphs.as_mut().and_then(|g| g.tap_bufs.remove(&vt))
        };
        let tap_buf = match pool_buf {
            Some(buf) => buf,
            None => e.uninit(vt * burst.n_taps * n_embd)?,
        };
        sess.cache.dflash_taps = Some(DflashTapSink {
            layer_ids: c.target_layer_ids.clone(),
            buf: tap_buf,
            hidden: n_embd,
            t: vt,
            base: 0,
            origin: 0,
        });
        // Composition guard (sampled admission × model-owned pool, this train's
        // cross-product): the slab flag is a per-round statement, but only the
        // graphs-aware verify (`_am_ckpt_dev`) clears it. Serve sessions MIX arms
        // within one process-lifetime pool — a SAMPLED round rides the raw-logits
        // twins (no graphs param) and must not inherit `round_slab=true` from a
        // previous greedy session's captured round, or its commit is steered at
        // slabs the round never wrote. Clear at the round boundary; the deferred
        // arm re-derives it inside the verify. (The bin arm has the same shape but
        // fixes its sampling mode per process, so no mixed rounds exist there.)
        if let Some(g) = vgraphs.as_mut() {
            g.round_slab = false;
        }
        Ok(Some(DsparkRoundPrep {
            start,
            vt,
            cand,
            prop,
            chain_dev,
            deferred,
            ckpt_on,
            dl,
            snap_legacy,
            local_taps,
        }))
    }

    /// The round's per-session verify (the serial path): the armed sink collects the
    /// drafter taps, and the stash checkpoint the commit reads is filled.
    fn dspark_round_verify(
        &self,
        e: &Engine,
        sess: &mut DsparkSpecSession,
        burst: &DsparkBurst<'_, '_>,
        prep: &mut DsparkRoundPrep,
        vgraphs: &mut Option<crate::spec::DsparkVerifyGraphs>,
    ) -> Result<DsparkVerified, Box<dyn std::error::Error>> {
        let (start, vt, ckpt_on) = (prep.start, prep.vt, prep.ckpt_on);
        // The whole fallible verify window runs inside a closure so the Err path
        // can return the sink buffer to the ctx pool before propagating — the
        // serve-surface twin of the EOS-orphan lesson: a mid-verify error
        // propagates OUT of the burst, the request dies, the session's cache is
        // dropped — but the PROCESS (and the pool, with the tap-buffer address
        // baked into its captures) lives on. Recover the ctx-owned buffer before
        // the error escapes, or the next session's replayed tap copies write
        // freed memory. The bin arm has no such path (a gate-binary error ends
        // the process).
        let verify_out = (|| -> Result<DsparkVerified, Box<dyn std::error::Error>> {
            if burst.sp_on.is_some() || burst.sp_gp.is_some() {
                // SAMPLED: raw verify logits for the rejection walk (bin-arm twin).
                if ckpt_on {
                    let (tl, vck) = self.dspark_verify_t_logits_ckpt(
                        e,
                        &prep.cand[..vt],
                        start,
                        &mut sess.cache,
                    )?;
                    Ok((Vec::new(), Some(tl), Some(vck)))
                } else {
                    Ok((
                        Vec::new(),
                        Some(self.dspark_verify_t_logits(
                            e,
                            &prep.cand[..vt],
                            start,
                            &mut sess.cache,
                        )?),
                        None,
                    ))
                }
            } else if prep.deferred {
                // Slice 2: device-token verify + ONE merged readback (see the bin arm).
                let chain_d = prep
                    .chain_dev
                    .as_ref()
                    .expect("deferred implies greedy chain");
                let g = burst.embd_gpu.expect("deferred implies resident embed");
                let (am_d, vck) = self.dspark_verify_t_am_ckpt_dev(
                    e,
                    chain_d,
                    vt,
                    start,
                    &mut sess.cache,
                    (g, burst.embd_qt, burst.embd_rb),
                    vgraphs.as_mut(),
                )?;
                let ch = e.stream().clone_dtoh(chain_d)?;
                let am = e.stream().clone_dtoh(&am_d)?;
                e.stream().synchronize()?;
                prep.cand.push(sess.last);
                prep.cand.extend_from_slice(&ch[1..]);
                Ok((am, None, Some(vck)))
            } else if ckpt_on {
                let (vam, vck) =
                    self.dspark_verify_t_am_ckpt(e, &prep.cand[..vt], start, &mut sess.cache)?;
                Ok((vam, None, Some(vck)))
            } else {
                Ok((
                    self.dspark_verify_t_am(e, &prep.cand[..vt], start, &mut sess.cache)?,
                    None,
                    None,
                ))
            }
        })();
        match verify_out {
            Ok(v) => Ok(v),
            Err(err) => {
                if let Some(taps) = sess.cache.dflash_taps.take()
                    && !prep.local_taps
                    && let Some(g) = vgraphs.as_mut()
                {
                    g.tap_bufs.insert(vt, taps.buf);
                }
                Err(err)
            }
        }
    }

    /// The round after its verify: accept walk, eos/budget clamp, commit/rollback, drafter KV
    /// ingest of the kept rows' taps, round-cadence flush, the ladder update.
    #[allow(clippy::too_many_arguments)] // allow: the round's parts plus the shared pool
    fn dspark_round_finish(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        sess: &mut DsparkSpecSession,
        burst: &mut DsparkBurst<'_, '_>,
        prep: DsparkRoundPrep,
        verified: DsparkVerified,
        vgraphs: &mut Option<crate::spec::DsparkVerifyGraphs>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (n_embd, n_taps, n_vocab) = (burst.n_embd, burst.n_taps, burst.n_vocab);
        let DsparkRoundPrep {
            start,
            vt,
            cand,
            prop,
            dl,
            snap_legacy,
            local_taps,
            ..
        } = prep;
        let (vam, tl, vck) = verified;
        let taps = sess.cache.dflash_taps.take().unwrap();
        // Return the tap buffer to the ctx pool IMMEDIATELY — an EOS/budget break
        // between accept and ingest must never orphan an address the captured graphs
        // bake (the bin arm's lesson, and it holds doubly here: the pool outlives
        // the SESSION, not just the round). Ingest reads it borrowed.
        let tap_local: Option<CudaSlice<f32>> = match vgraphs.as_mut() {
            Some(g) if !local_taps => {
                g.tap_bufs.insert(vt, taps.buf);
                None
            }
            _ => Some(taps.buf),
        };
        let tap_ref: &CudaSlice<f32> = match &tap_local {
            Some(b) => b,
            None => &vgraphs.as_ref().expect("ctx present above").tap_bufs[&vt],
        };
        let snap: &crate::cache::CacheSnapshot = match sess.snapb.as_ref() {
            Some(sb) => &sb.snap,
            None => snap_legacy
                .as_ref()
                .expect("a round without a batched snap took the legacy snapshot"),
        };

        // ---- accept ----
        // Penalized-sampled: anchor joins the window before the walk (committed this
        // round via the out.push below); accepted drafts extend it after — identical
        // to the bin arm.
        if burst.pen_on {
            sess.pen_hist.push(sess.last);
        }
        let (m, next) = match (burst.sp_on.as_ref(), tl.as_ref()) {
            (Some(sp), Some(tl)) => {
                let w0 = sess
                    .pen_hist
                    .len()
                    .saturating_sub(sp.penalty_last_n.min(crate::spec::PEN_WINDOW_MAX));
                dspark_accept_sampled(
                    e,
                    tl,
                    &cand,
                    vt,
                    n_vocab,
                    &dl,
                    prop.as_ref()
                        .expect("sampled round without a proposal record"),
                    sp,
                    &sess.pen_hist[w0..],
                    &mut sess.sctr,
                    &mut sess.uctr,
                )?
            }
            (None, Some(tl)) => {
                let sp = burst
                    .sp_gp
                    .as_ref()
                    .expect("logits verify without sampling is the greedy-penalised arm");
                let w0 = sess
                    .pen_hist
                    .len()
                    .saturating_sub(sp.penalty_last_n.min(crate::spec::PEN_WINDOW_MAX));
                dspark_accept_greedy_penalized(e, tl, &cand, vt, n_vocab, sp, &sess.pen_hist[w0..])?
            }
            _ => {
                let m = dspark_accept_prefix(&cand, &vam, vt);
                crate::check_tokens(&vam[..=m], n_vocab)?;
                (m, vam[m])
            }
        };
        burst.drafted += vt - 1;
        burst.accepted_n += m;
        // keep = the rows this round adds to the PUBLIC stream. Without eos that is
        // the anchor + all accepted drafts (m+1). With eos it is the anchor + drafts
        // UP TO AND INCLUDING eos: the walk may accept real tokens past eos (they are
        // the model's own continuation), but emission stops at eos, and a parked
        // session whose cache holds rows past the public stream can never resume —
        // the park gate `pos() == fed` would refuse every eos-terminated stream
        // (measured: 7/8 turns on the mtreuse gate, overshoot 1-6 rows). Truncating
        // the commit at eos uses the SAME prefix-commit machinery as a mid-round
        // rejection, so the hybrid (GDN) state is exact by the same argument.
        // Emitted bytes are untouched — this only changes post-eos cache state.
        let mut keep = m + 1;
        let mut terminal = false;
        if burst.eos.contains(&sess.last) {
            terminal = true;
            keep = 1;
        } else {
            for (j, &dt) in cand[1..=m].iter().enumerate() {
                if burst.eos.contains(&dt) {
                    terminal = true;
                    keep = j + 2; // anchor + drafts through eos
                    break;
                }
            }
        }
        // The request's max_tokens boundary is also a commit boundary, not merely an
        // output slice. It is NOT the scheduler's smaller per-tick burst quantum: accepted
        // surplus crossing that quantum stays public and the session remains live. Only at
        // the true request boundary do we keep the publishable prefix so cache.pos == fed at
        // retire and mark the session terminal until a non-empty next-turn suffix resumes
        // it. This uses the same prefix-commit machinery as EOS/rejection and makes
        // max-token sessions safe to park instead of permanently cold (Hermes
        // `f22a180d1638b95a`).
        let (bounded_keep, budget_terminal) =
            dspark_commit_limit(keep, burst.out.len(), burst.request_room);
        keep = bounded_keep;
        terminal |= budget_terminal;
        burst.out.push(sess.last);
        burst.out.extend_from_slice(&cand[1..keep]);
        sess.done = terminal;
        if burst.pen_on {
            // Only the PUBLIC drafts feed the penalty window — tokens accepted past
            // eos never reach the stream, and a resumed session must not penalize
            // ghosts (the parked pen_hist seeds the resume's window).
            sess.pen_hist.extend_from_slice(&cand[1..keep]);
        }

        // ---- commit/rollback (stash arm default; replay oracle kept) ----
        // Slice 3: rounds whose linear column stash lives in the graphs ctx's slabs
        // commit through the slab twin (same semantics, slab-addressed sources) —
        // identical to the bin arm's dispatch.
        let slab_commit = vgraphs.as_ref().map(|g| g.round_slab).unwrap_or(false);
        if keep < vt {
            if slab_commit {
                self.dspark_commit_prefix_slab(
                    e,
                    &mut sess.cache,
                    snap,
                    vgraphs.as_ref().expect("slab_commit implies ctx"),
                    keep,
                )?;
            } else if let Some(vck) = vck.as_ref() {
                self.dspark_commit_prefix(e, &mut sess.cache, snap, vck, keep)?;
            } else {
                crate::pp::restore_cache_checkpoint(e, self, None, &mut sess.cache, snap)?;
                debug_assert_eq!(sess.cache.pos, start, "rollback landed off the round start");
                let ram = self.dspark_verify_t_am(e, &cand[..keep], start, &mut sess.cache)?;
                if burst.sp_on.is_none() {
                    // greedy-only oracle; the sampled arm replays to rebuild state.
                    debug_assert_eq!(
                        &ram[..],
                        &vam[..keep],
                        "prefix replay must reproduce the verify argmaxes"
                    );
                }
            }
        }

        // ---- ingest the kept rows' ctx features into the draft KV ----
        {
            let tv = e.view(tap_ref, vt * n_taps * n_embd);
            let keep_view = tv.slice(0..keep * n_taps * n_embd);
            let mut kept = e.uninit(keep * n_taps * n_embd)?;
            e.copy_view_into(&mut kept, 0, &keep_view, keep * n_taps * n_embd)?;
            let f = draft.ctx_features(e, &kept, keep)?;
            let pos_k: Vec<i32> = ((sess.ctx_len as i32)..(sess.ctx_len + keep) as i32).collect();
            draft.ingest_ctx(e, &mut sess.dkv, &f, &pos_k, keep)?;
            sess.ctx_len += keep;
        }
        // ROUND CADENCE (memra#249 lever 22b). Every fallible step of this round has
        // now succeeded — the trunk commit/rollback and the draft-KV ingest both ran —
        // so the round's tokens are final and can be published before the burst ends.
        // Placed before the `done` return so a terminal round flushes too.
        if let Some(cb) = burst.on_commit.as_mut() {
            // The continue-verdict (memra#1207): false once the request's stream has ended,
            // and `live` ends the burst at this round boundary, as a reached target does.
            burst.keep_going = cb(&burst.out[burst.flushed..]);
            burst.flushed = burst.out.len();
        }
        if sess.done {
            // EOS or the public budget landed this round: cache, draft KV and ctx_len are
            // all clamped to the public stream (park shape); `next` is beyond the terminal
            // boundary and must not become the anchor of a resumed session.
            return Ok(());
        }
        sess.last = next;
        // Ladder update only: confidence policies recompute vt from the
        // accept-rate head or DFlash2 selector-q every round; their carry
        // keeps observability (sess.vt = the last confidence-sized window).
        if burst.vt_policy.is_confidence() {
            sess.vt = vt;
        } else if burst.adapt {
            sess.vt = ladder_vt(m, burst.vt_cap);
        }
        Ok(())
    }

    /// The burst tail: the cadence invariant and the first-burst allocation trace.
    fn dspark_burst_end(
        &self,
        e: &Engine,
        burst: DsparkBurst<'_, '_>,
    ) -> Result<(Vec<u32>, usize, usize), Box<dyn std::error::Error>> {
        debug_assert!(
            burst.on_commit.is_none() || burst.flushed == burst.out.len(),
            "every committed token must have been handed to on_commit"
        );
        if burst.trace_first {
            trace_allocation_phase(e, "first-burst-after")?;
        }
        Ok((burst.out, burst.drafted, burst.accepted_n))
    }

    /// LOCKSTEP POOLED DSPARK BURSTS (lane/batch-spec step 5), the DFlash2 twin of
    /// `generate_spec_sessions_pooled`. Runs one continuation burst for every request, round
    /// by round: each session's round runs `dspark_round_prepare` exactly as its serial burst
    /// would, then the round's verifies run as pooled forwards over consecutive sessions, at
    /// most 16 rows each (`dspark_verify_pooled`: bitwise the per-session forward, taps and
    /// stash checkpoint included), each forward's rounds finished (`dspark_round_finish`)
    /// before the next forward runs. A session leaves the lockstep when its own loop condition
    /// ends. Every session-visible computation is its own, so each output is the serial
    /// burst's.
    ///
    /// Memory: admission charges one round's transients, and a round's stash checkpoint is
    /// most of them (every linear layer's state per verify column). A pooled forward holds its
    /// members' checkpoints together, so a member joins only while the extra fits the device
    /// headroom above the transient floor (`pooled_verify_headroom`); the rest verify
    /// serially, which is the same bytes.
    ///
    /// The model's verify-graph pool is ONE mutex a burst holds for its whole run, so the
    /// cohort holds it once for all members. Pooled rounds own their tap buffers
    /// (`local_taps`); only the deferred greedy-chain arm replays captured graphs, and a
    /// DFlash2 drafter never takes it, so a non-DFlash2 drafter runs every burst serially.
    ///
    /// Outcomes come back in request order. An error in one session's round ends only that
    /// session; a pooled verify error ends every session of that forward.
    pub fn dspark_spec_sessions_pooled<'a>(
        &self,
        e: &Engine,
        draft: &DflashDraft,
        reqs: Vec<DsparkPooledReq<'a>>,
    ) -> Vec<crate::spec::PooledBurstResult> {
        let _numeric = self.enter_numeric();
        if draft.dflash2.is_none() || !self.dspark_pool_capable() {
            return reqs
                .into_iter()
                .map(|r| {
                    let mut hook = r.on_commit;
                    let on_commit: Option<crate::glm_spec::CommitHook<'_>> = match hook.as_mut() {
                        Some(h) => Some(&mut **h),
                        None => None,
                    };
                    let out = self.dspark_spec_session_burst_inner(
                        e,
                        draft,
                        &mut *r.sess,
                        r.burst_target,
                        r.request_room,
                        r.eos,
                        on_commit,
                    );
                    dspark_member_end(r.on_end, &out, r.sess, 0);
                    out
                })
                .collect();
        }
        let n = reqs.len();
        let mut outcomes: Vec<Option<crate::spec::PooledBurstResult>> =
            (0..n).map(|_| None).collect();
        let mut hooks: Vec<Option<DsparkPooledHook<'a>>> = Vec::with_capacity(n);
        let mut ends: Vec<Option<crate::spec::PooledEndHook<'a>>> = Vec::with_capacity(n);
        let mut sessions: Vec<&'a mut DsparkSpecSession> = Vec::with_capacity(n);
        let mut args: Vec<(usize, usize, &'a [u32])> = Vec::with_capacity(n);
        for r in reqs {
            hooks.push(r.on_commit);
            ends.push(r.on_end);
            sessions.push(r.sess);
            args.push((r.burst_target, r.request_room, r.eos));
        }
        let mut vg_guard = self.dspark_vgraphs.lock().unwrap();
        let vg: &mut Option<crate::spec::DsparkVerifyGraphs> = &mut vg_guard;
        let mut bursts: Vec<Option<DsparkBurst<'_, '_>>> = Vec::with_capacity(n);
        for (j, (((bt, rr, eos), hook), sess)) in args
            .into_iter()
            .zip(hooks.iter_mut())
            .zip(sessions.iter())
            .enumerate()
        {
            let on_commit: Option<crate::glm_spec::CommitHook<'_>> = match hook {
                Some(h) => Some(&mut **h),
                None => None,
            };
            let begun = self
                .dspark_burst_begin(e, draft, sess, bt, rr, eos, on_commit)
                .and_then(|b| self.dspark_burst_vg_engage(e, sess, &b, vg).map(|()| b));
            match begun {
                Ok(b) => bursts.push(Some(b)),
                Err(err) => {
                    outcomes[j] = Some(Err(err));
                    bursts.push(None);
                }
            }
        }
        loop {
            // Prepare every live session (its own loop condition first).
            let mut preps: Vec<Option<DsparkRoundPrep>> = (0..n).map(|_| None).collect();
            for j in 0..n {
                let Some(b) = bursts[j].as_mut() else {
                    continue;
                };
                let sess = &mut *sessions[j];
                let prep = if b.live(sess) {
                    self.dspark_round_prepare(e, draft, sess, b, vg, true)
                } else {
                    Ok(None)
                };
                match prep {
                    Ok(Some(p)) => preps[j] = Some(p),
                    Ok(None) => {
                        let b = bursts[j].take().unwrap();
                        let r = self.dspark_burst_end(e, b);
                        // memra#1209: the member's caller settles it now, not when the cohort
                        // returns.
                        let running = crate::spec::pooled_members_running(
                            bursts
                                .iter()
                                .zip(sessions.iter())
                                .map(|(b, s)| b.as_ref().is_some_and(|b| b.live(s))),
                            j,
                        );
                        dspark_member_end(ends[j].take(), &r, &*sessions[j], running);
                        outcomes[j] = Some(r);
                    }
                    Err(err) => {
                        sess.cache.dflash_taps = None;
                        bursts[j] = None;
                        outcomes[j] = Some(Err(err));
                    }
                }
            }
            if preps.iter().all(Option::is_none) {
                break;
            }
            // Verify, then finish, one forward at a time: a pooled forward over consecutive
            // pool-ready rounds (at most 16 rows), or one round's serial verify. Finishing a
            // forward's rounds before the next forward runs bounds the live verify checkpoints
            // (each round's per-column GDN state slabs, ~1 GB per round on a 27B) to one
            // forward's members, where a serial burst holds one round's.
            let col_bytes = self.dspark_verify_ckpt_col_bytes();
            let n_vocab = self.output.out_features();
            let mut j = 0;
            while j < n {
                if preps[j].is_none() {
                    j += 1;
                    continue;
                }
                // The forward's members: consecutive non-deferred rounds while the rows fit 16
                // and the memory the pooled forward needs beyond one serial round (the other
                // members' checkpoints and logits rows) fits the device headroom left above
                // the admission's one-round transient floor.
                let mut members: Vec<usize> = vec![j];
                if !preps[j].as_ref().unwrap().deferred {
                    let headroom = crate::spec::pooled_verify_headroom(e);
                    let need = |p: &DsparkRoundPrep| {
                        (if p.ckpt_on { (p.vt - 1) * col_bytes } else { 0 })
                            + 2 * p.vt * n_vocab * std::mem::size_of::<f32>()
                    };
                    let first = preps[j].as_ref().unwrap();
                    let (mut rows, mut sum, mut max) = (first.vt, need(first), need(first));
                    let mut m = j + 1;
                    while m < n {
                        let Some(p) = preps[m].as_ref() else {
                            m += 1;
                            continue;
                        };
                        if p.deferred || rows + p.vt > 16 {
                            break;
                        }
                        let (s2, x2) = (sum + need(p), max.max(need(p)));
                        if s2 - x2 > headroom {
                            static NOTED: std::sync::Once = std::sync::Once::new();
                            NOTED.call_once(|| {
                                eprintln!(
                                    "[spec-pool] pooled DFlash2 forward capped by VRAM headroom: \
                                     {} more MB needed, {} MB above the transient floor",
                                    (s2 - x2) >> 20,
                                    headroom >> 20
                                )
                            });
                            break;
                        }
                        (rows, sum, max) = (rows + p.vt, s2, x2);
                        members.push(m);
                        m += 1;
                    }
                }
                let mut verified: Vec<Option<DsparkVerified>> = (0..n).map(|_| None).collect();
                let mut failed: Vec<Option<String>> = (0..n).map(|_| None).collect();
                if members.len() >= 2 {
                    let pooled = {
                        let mut segs: Vec<crate::spec::DsparkPooledSeg<'_>> =
                            Vec::with_capacity(members.len());
                        for (m, sess) in sessions.iter_mut().enumerate() {
                            if let Some(p) = preps[m].as_ref().filter(|_| members.contains(&m)) {
                                segs.push(crate::spec::DsparkPooledSeg {
                                    cache: &mut sess.cache,
                                    tokens: &p.cand[..p.vt],
                                    ckpt: p.ckpt_on,
                                });
                            }
                        }
                        self.dspark_verify_pooled(e, &mut segs)
                    };
                    match pooled {
                        Ok(Some(outs)) => {
                            for (&m, (logits, vck)) in members.iter().zip(outs) {
                                let b = bursts[m].as_ref().expect("prepared rounds are live");
                                let vt = preps[m].as_ref().unwrap().vt;
                                // The serial verify's own read of the forward: raw logits for
                                // the logits arms, else its per-row device argmax walk.
                                let v = if b.logits_verify() {
                                    Ok((Vec::new(), Some(logits), vck))
                                } else {
                                    dspark_rows_argmax(e, &logits, vt, n_vocab)
                                        .map(|am| (am, None, vck))
                                };
                                match v {
                                    Ok(v) => verified[m] = Some(v),
                                    Err(err) => failed[m] = Some(err.to_string()),
                                }
                            }
                        }
                        // Not poolable after all (a row outside the attention window): the
                        // members verify serially below, nothing was mutated.
                        Ok(None) => {}
                        Err(err) => {
                            for &m in &members {
                                failed[m] = Some(format!("pooled dspark verify: {err}"));
                            }
                        }
                    }
                }
                // Finish this forward's rounds, serial verify for rounds the pool did not take.
                for &m in &members {
                    let mut prep = preps[m].take().expect("members are prepared rounds");
                    let sess = &mut *sessions[m];
                    if let Some(msg) = failed[m].take() {
                        sess.cache.dflash_taps = None;
                        bursts[m] = None;
                        outcomes[m] = Some(Err(msg.into()));
                        continue;
                    }
                    let b = bursts[m]
                        .as_mut()
                        .expect("prepared rounds have a live burst");
                    let v = match verified[m].take() {
                        Some(v) => Ok(v),
                        None => self.dspark_round_verify(e, sess, b, &mut prep, vg),
                    };
                    let r =
                        v.and_then(|v| self.dspark_round_finish(e, draft, sess, b, prep, v, vg));
                    if let Err(err) = r {
                        sess.cache.dflash_taps = None;
                        bursts[m] = None;
                        outcomes[m] = Some(Err(err));
                    }
                }
                j = members.last().unwrap() + 1;
            }
        }
        outcomes
            .into_iter()
            .map(|o| o.expect("every pooled dspark burst reaches an outcome"))
            .collect()
    }
}

/// The per-row device argmax walk and readback `dspark_verify_t_am_ckpt` runs over its own
/// forward's logits, here over one session's rows of a pooled forward.
fn dspark_rows_argmax(
    e: &Engine,
    logits: &CudaSlice<f32>,
    t: usize,
    n_vocab: usize,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let mut am_d = e.stream().alloc_zeros::<u32>(t)?;
    for r in 0..t {
        e.argmax_token_device_col(logits, r, n_vocab, &mut am_d, r)?;
    }
    e.dtoh_u32(&am_d)
}

/// A pooled dspark burst's round-cadence hook, owned by its request.
pub type DsparkPooledHook<'a> = Box<dyn FnMut(&[u32]) -> bool + 'a>;

/// One session's continuation burst in a pooled dspark cohort
/// (`HybridModel::dspark_spec_sessions_pooled`): the serial `dspark_spec_session_burst`
/// arguments.
pub struct DsparkPooledReq<'a> {
    pub sess: &'a mut DsparkSpecSession,
    pub burst_target: usize,
    pub request_room: usize,
    pub eos: &'a [u32],
    pub on_commit: Option<DsparkPooledHook<'a>>,
    /// `PooledBurstReq::on_end` (memra#1209): called once with an Ok outcome, at the round
    /// the member's burst ends.
    pub on_end: Option<crate::spec::PooledEndHook<'a>>,
}

/// Call a dspark member's end hook with its Ok outcome and the session's round count.
fn dspark_member_end(
    hook: Option<crate::spec::PooledEndHook<'_>>,
    r: &crate::spec::PooledBurstResult,
    sess: &DsparkSpecSession,
    members_running: usize,
) {
    if let (Ok((out, d, a)), Some(h)) = (r, hook) {
        h(&crate::spec::PooledMemberEnd {
            burst: out,
            drafted: *d,
            accepted: *a,
            telemetry: None,
            rounds: Some(sess.rounds),
            members_running,
        });
    }
}

/// One dspark serving burst in flight (`dspark_burst_begin`): the prologue's fixed inputs,
/// the committed tokens so far and the round-cadence hook. The serial burst and a pooled
/// cohort drive the same rounds through it.
struct DsparkBurst<'m, 'h> {
    trace_first: bool,
    n_embd: usize,
    n_taps: usize,
    n_vocab: usize,
    nd: usize,
    r0: usize,
    vt_cap: usize,
    adapt: bool,
    vt_policy: DsparkVtPolicy,
    sp_on: Option<crate::spec::SpecSampling>,
    sp_gp: Option<crate::spec::SpecSampling>,
    pen_on: bool,
    embd_qt: i32,
    embd_rb: usize,
    embd_gpu: Option<&'m CudaSlice<u8>>,
    burst_target: usize,
    request_room: usize,
    eos: Vec<u32>,
    out: Vec<u32>,
    flushed: usize,
    drafted: usize,
    accepted_n: usize,
    on_commit: Option<crate::glm_spec::CommitHook<'h>>,
    /// The commit hook's last continue-verdict (memra#1207); true without a hook.
    keep_going: bool,
}

impl DsparkBurst<'_, '_> {
    /// The serial loop's condition: room left in this burst, the session not terminal, and
    /// the commit hook's last verdict "continue" (memra#1207).
    fn live(&self, sess: &DsparkSpecSession) -> bool {
        self.keep_going && self.out.len() < self.burst_target && !sess.done
    }

    /// Whether this round's verify reads raw logits (the sampled and greedy-penalised arms)
    /// rather than per-row argmaxes.
    fn logits_verify(&self) -> bool {
        self.sp_on.is_some() || self.sp_gp.is_some()
    }
}

/// One dspark round paused at its verify boundary (`dspark_round_prepare`).
struct DsparkRoundPrep {
    start: usize,
    vt: usize,
    /// `[anchor, drafts...]`; the verify rows are `cand[..vt]` (a deferred round builds it
    /// at the verify's merged readback).
    cand: Vec<u32>,
    prop: Option<DsparkDraftSample>,
    chain_dev: Option<CudaSlice<u32>>,
    deferred: bool,
    ckpt_on: bool,
    dl: CudaSlice<f32>,
    snap_legacy: Option<crate::cache::CacheSnapshot>,
    local_taps: bool,
}

/// A dspark verify's outputs: per-row argmaxes (greedy arms), raw `[vt, n_vocab]` logits
/// (logits arms) and the stash checkpoint the partial-accept commit reads.
type DsparkVerified = (
    Vec<u32>,
    Option<CudaSlice<f32>>,
    Option<crate::spec::DsparkVerifyCkpt>,
);

// ================= Harvest-convention gate (CPU; DSPARK-POSTMORTEM-20260820.md) =========
// The parity oracle is row-count-agnostic (it reproduces the markov MODULE on whatever
// rows it is fed) and the E2E gate is harvest-independent (verify-side truth), so
// NEITHER can catch a wrong row->position mapping — that blindness is how the q38
// misalignment shipped. These tests pin the convention itself as logic the round
// consumes, so a mutation back to the mask-fill harvest under the Dspark variant fails
// HERE, naming the convention.
#[cfg(test)]
mod dflash2_tests {

    /// The tail-import refusal arms (lane/dspark-draft-plane-20260827 review finding: these
    /// were claimed tested and were not). Pure, so they run everywhere; the geometry mirrors
    /// the served DFlash2 drafter (5 layers, 8 kv x 128 dim f32 rows, window 2048 + block 8).
    #[test]
    fn tail_import_refuses_every_geometry_disagreement_and_accepts_the_exported_shape() {
        let rb = 8 * 128 * 4; // n_kv * head_dim * f32
        let win = 2048 + 8; // window_rows = sliding_window + block
        // THE EXPORTED SHAPE: window_rows ending exactly at len, same geometry — accepted.
        assert!(
            super::tail_geometry_ok(5, rb, 30_329 - win, win, 30_329, 0, 5, rb, win, 34_433)
                .is_ok()
        );
        // A short history where the tail IS the whole history — accepted.
        assert!(super::tail_geometry_ok(5, rb, 0, 100, 100, 0, 5, rb, win, 34_433).is_ok());
        // FLOOR-BEARING (lane/spec-exclusions-20260902): a cold-drafter exporter at floor
        // 30_000 owns rows [30_000, 30_329) only, so its 329-row tail is everything readable
        // above the floor — accepted; the same 329 rows from a floor-0 exporter are the
        // truncation the pre-lane rule refuses, verbatim; a tail claiming rows BELOW its
        // exporter's floor is a geometry lie and refuses by name.
        assert!(
            super::tail_geometry_ok(5, rb, 30_000, 329, 30_329, 30_000, 5, rb, win, 34_433).is_ok()
        );
        assert_eq!(
            super::tail_geometry_ok(5, rb, 30_000, 329, 30_329, 0, 5, rb, win, 34_433).unwrap_err(),
            "tail shorter than the drafter's readable window"
        );
        assert_eq!(
            super::tail_geometry_ok(5, rb, 29_990, 339, 30_329, 30_000, 5, rb, win, 34_433)
                .unwrap_err(),
            "tail starts below its exporter's context floor"
        );
        // Every refusal arm, each by name:
        let arm = |l, r, b, rows, len, cap| {
            super::tail_geometry_ok(l, r, b, rows, len, 0, 5, rb, win, cap)
        };
        assert_eq!(
            arm(4, rb, 30_329 - win, win, 30_329, 34_433).unwrap_err(),
            "layer count differs from the live drafter"
        );
        assert_eq!(
            arm(5, rb - 4, 30_329 - win, win, 30_329, 34_433).unwrap_err(),
            "row geometry differs from the live drafter"
        );
        assert_eq!(
            arm(5, rb, 30_329 - win, win, 30_329, 30_000).unwrap_err(),
            "logical length exceeds the session cap"
        );
        // THE RUN-2 BUG, pinned: a tail whose base+rows lands past its own logical length —
        // the export-at-current-length defect the gate caught on the box.
        assert_eq!(
            arm(5, rb, 30_364 - win, win, 30_329, 34_433).unwrap_err(),
            "tail does not end at its own logical length"
        );
        assert_eq!(
            arm(5, rb, 30_329 - (win - 100), win - 100, 30_329, 34_433).unwrap_err(),
            "tail shorter than the drafter's readable window"
        );
    }

    use super::{
        DsparkHarvest, dflash2_walk_greedy, dflash2_walk_sampled, dspark_commit_limit,
        rejection_accept_len,
    };

    // ================= memra#95: the full-cover restore panic =================
    //
    // `walk: candidate 4294967295 outside codebook vocab` (the greedy and sampled walk
    // asserts) on the FIRST round of a `MEMRA_GLM5_SPEC_FULLCOVER=1` restored session,
    // fleet-fatal. `4294967295` is the top-k selector's exhausted-slot sentinel, so the
    // draft logits row was NaN. The row was NaN because the drafter ctx KV is imported on
    // the CALLER's stream at admission (`DflashKv::from_tail`) while round 1 reads it
    // through `glm5_head_engine`, which under a live ppN split is the last stage's OWN
    // Engine used OUTSIDE any `rt.enter` scope, i.e. that Engine's own stream. Nothing
    // ordered the two.
    //
    // THE RETRACTED THEORY, kept because it is what made a wrong fix look right (review
    // round 1 on PR #100): "the full-cover arm never calls `prime_cache` and therefore
    // never inherits `prime_cache_hyper_ppn`'s `fence_stages_behind`". That fence has the
    // SAME blind spot — it orders `StageRt::stream`, the enter-scope stream, not a stage
    // ENGINE's own stream — so inheriting it would have fixed nothing. What actually shields
    // the suffix arm is that `prime_cache` returns its logits through `Engine::dtoh`, which
    // is `stream().synchronize()` on the caller. The full-cover arm has no prime and no
    // device readback at all between the import and the round (its anchor comes from the
    // entry's host-side boundary logits), which is why it is the only exposed path, and why
    // only round 1 dies: from round 2 on, `dflash2_propose_*`'s own `dtoh_u32` drains the
    // head engine.
    //
    // Two gates below: the ordering seam (asserted on the ENGINE-ordering helper, so it
    // rejects the `fence_stages_behind` shape too), and the blast radius.

    /// The sentinel a top-k row that could not be filled carries into the walk.
    #[test]
    fn an_unfilled_selector_slot_is_refused_by_name_not_clamped() {
        // top_k = 4, one draft slot; the selector filled two slots and gave up, which is what
        // `topk_rows_f32` writes for a partially finite row.
        let cand = [7u32, 11, super::TOPK_EMPTY_SLOT, super::TOPK_EMPTY_SLOT];
        let why = super::dflash2_guard_candidates(&cand, 1000, "gate")
            .expect_err("an exhausted slot must be refused");
        assert!(why.contains("slot 2"), "{why}");
        assert!(why.contains("4294967295"), "{why}");
        assert!(
            why.contains("exhausted-slot sentinel") && why.contains("NaN"),
            "the refusal must name the mechanism, not just the number: {why}"
        );
        // THE OBSERVED SHAPE (memra#95): a fully NaN row fills EVERY slot with the sentinel,
        // so the refusal has to bite at slot 0, before the walk's `prev` chain even starts.
        let all_nan = [super::TOPK_EMPTY_SLOT; 4];
        let why0 = super::dflash2_guard_candidates(&all_nan, 1000, "gate")
            .expect_err("an all-sentinel row must be refused");
        assert!(why0.contains("slot 0"), "{why0}");
        // An ordinary out-of-range id is refused too (the trimmed head's rank space is
        // narrower than the vocab, and a remap of a bad rank would panic in the map).
        assert!(super::dflash2_guard_candidates(&[7, 1000], 1000, "gate").is_err());
        // A well-formed row passes, and the bound is exclusive.
        super::dflash2_guard_candidates(&[0, 999, 500, 1], 1000, "gate").expect("clean row");
    }

    /// The walk's own assert is the LAST line of defence and stays exactly where it is:
    /// the guard above refuses one request, this refuses the round.
    #[test]
    #[should_panic(expected = "walk: candidate")]
    fn the_walk_assert_survives_the_guard() {
        const VOCAB: usize = 8;
        const RANK: usize = 2;
        const TOPK: usize = 2;
        let pred = vec![0u8; VOCAB * RANK * 2];
        let succ = vec![0u8; VOCAB * RANK * 2];
        let cand = [1u32, super::TOPK_EMPTY_SLOT];
        let _ = dflash2_walk_greedy(
            &pred,
            &succ,
            VOCAB,
            RANK,
            TOPK,
            &[0.0; TOPK],
            &cand,
            &[0.0; RANK],
            0,
            1,
        );
    }

    /// WIRING GATE (invocations in comment-stripped source, never prose, the
    /// wiring-assertions-match-prose law). Both halves of the memra#95 fix are LIVE code.
    ///
    /// The ordering half is asserted on the ENGINE-ordering seam, not on
    /// `fence_stages_behind`: that distinction IS the defect (a stage's enter-scope stream is
    /// not the stage Engine's own stream, and the draft phase runs on the latter), so a gate
    /// that accepted either would accept the broken shape.
    #[test]
    fn the_fullcover_restore_ordering_seam_is_live_in_comment_stripped_source() {
        let strip = |src: &str| -> String {
            src.lines()
                .map(|l| l.split("//").next().unwrap_or(""))
                .collect::<Vec<_>>()
                .join("\n")
        };

        // 1. THE CAUSE. `glm5_prime_restored_start` (what the worker actually calls, and what
        //    the `glm5_spec_session_from_restored` OFF-arm wrapper drives) orders the
        //    head/drafter engine behind the caller BEFORE the suffix branch, so it covers the
        //    full-cover arm (which has no prime, and therefore no incidental host sync, to hide
        //    behind). Since lane/glm5-prime-yield the branch itself lives one level down, in
        //    `Glm5PrimeState::restored`, so this gate asserts BOTH halves: nothing in the
        //    builder branches on the suffix before the ordering, and the branch really is in
        //    the state constructor the ordering hands off to. Splitting them the other way
        //    (ordering after the handoff, or a suffix branch reintroduced above it) fails here.
        let glm5 = strip(include_str!("glm_spec.rs"));
        let body = glm5
            .find("pub fn glm5_prime_restored_start(")
            .expect("the restored-prime builder exists");
        let end = glm5[body..]
            .find("fn glm5_d2t(")
            .expect("the builder's end anchor exists")
            + body;
        let scope = &glm5[body..end];
        let eh = scope
            .find("let eh = self.glm5_head_engine(e)?;")
            .expect("the builder resolves the head engine");
        let order = scope
            .find("crate::pp::PpNRt::order_engine_behind(e, eh)?;")
            .expect(
                "the restored-prime builder must order the head engine's own stream behind \
                 the caller (fence_stages_behind is the WRONG seam: it orders enter-scope \
                 stage streams, and the draft phase never enters a stage)",
            );
        let handoff = scope
            .find("Glm5PrimeState::restored(")
            .expect("the builder hands the restored halves to the prime state");
        assert!(
            eh < order && order < handoff,
            "the ordering must sit between the head-engine binding and the handoff into the \
             prime state: after it so it names the right engine, before it so the prime-free \
             full-cover arm is covered"
        );
        // Unconditional: at the function's own body indentation, never tucked inside the
        // fullcover-door refusal above it or any other arm. A full-cover-only or suffix-only
        // ordering is exactly the shape memra#95 fixed.
        assert!(
            scope[..order].ends_with("\n        "),
            "the ordering must be unconditional in the builder body, not nested inside a branch"
        );
        let prime = strip(include_str!("glm_spec/prime.rs"));
        let live_prime = &prime[..prime
            .find("#[cfg(test)]")
            .expect("the prime adapter has a test module")];
        let restored = live_prime
            .find("pub(super) fn restored(")
            .expect("the restored prime-state constructor exists");
        let restored_end = live_prime[restored..]
            .find("pub fn boundary_logits(")
            .expect("the constructor's end anchor exists")
            + restored;
        assert!(
            live_prime[restored..restored_end].contains("let trunk = if suffix.is_empty() {"),
            "the full-cover/suffix branch must live in `Glm5PrimeState::restored`, downstream \
             of the ordering above; if it moves back up, the `order < handoff` assertion no \
             longer proves the prime-free arm is covered"
        );

        // 1b. The helper it calls really orders the ENGINE streams, not the stage streams.
        let pp = strip(include_str!("pp.rs"));
        let helper = pp
            .find("pub fn order_engine_behind(")
            .expect("the engine-ordering helper exists");
        let rest = &pp[helper..];
        let hbody = &rest[..rest.find("\n    pub fn ").unwrap_or(rest.len().min(2000))];
        assert!(
            hbody.contains("let s = src.stream();") && hbody.contains("dst.gpu.main_stream()"),
            "the helper must order the two ENGINES' own streams, source side through the \
             ambient-aware accessor and destination side through the override-blind one"
        );
        assert!(
            hbody.contains("if src.ctx() == dst.ctx() {"),
            "the context test must be VALUE equality: CudaContext::new allocates a fresh Arc \
             per call for the same primary context, so Arc::ptr_eq would make the async event \
             path dead code and every restored session would pay a host sync"
        );

        // 2. THE BLAST RADIUS. Both proposal seams guard the candidate buffer BEFORE the
        //    d2t remap (a sentinel would index the map out of bounds) and before the walk.
        let d2 = strip(include_str!("dflash.rs"));
        // Cut at the FIRST test module so no assertion can be satisfied by this test's own
        // string literals (the self-match trap the wiring-assertions law names). Note this
        // leaves only the pre-test part of the file live: a seam added AFTER the first
        // `#[cfg(test)]` would be invisible here and would need its own anchor.
        let live = &d2[..d2.find("#[cfg(test)]").expect("this file has test modules")];
        for (seam, arm) in [
            ("pub fn dflash2_propose_greedy_q(", "greedy"),
            ("pub(crate) fn dflash2_propose_sampled(", "sampled"),
        ] {
            let at = live
                .find(seam)
                .unwrap_or_else(|| panic!("{arm} proposal seam exists"));
            let window = live.get(at..at + 4000).unwrap_or(&live[at..]);
            let guard = window
                .find("dflash2_guard_candidates(&cand, n_vocab,")
                .unwrap_or_else(|| panic!("the {arm} proposal must guard its candidates"));
            let remap = window
                .find("*c = map[*c as usize];")
                .unwrap_or_else(|| panic!("the {arm} proposal still remaps through d2t"));
            assert!(
                guard < remap,
                "the {arm} guard must run before the d2t remap"
            );
        }
    }

    #[test]
    fn max_tokens_caps_the_committed_prefix_not_only_the_visible_slice() {
        // A round crossing the scheduler's 32-token quantum is not terminal when the
        // request still has room. The whole accepted prefix stays public and committed.
        assert_eq!(dspark_commit_limit(5, 30, 100), (5, false));
        // The same round at the true request boundary is clamped and terminal so the
        // parked cache cannot contain rows the worker did not publish.
        assert_eq!(dspark_commit_limit(5, 30, 33), (3, true));
        assert_eq!(dspark_commit_limit(2, 3, 10), (2, false));
        assert_eq!(dspark_commit_limit(1, 0, 1), (1, false));
    }

    /// f32 -> bf16 bytes (truncation; test values are bf16-exact small integers).
    fn bf16(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    const V: usize = 8; // test vocab
    const R: usize = 2; // selector rank
    const K: usize = 2; // top_k

    /// Codebooks for the chain tests: pred rows are one-hot-ish, succ rows chosen so
    /// the slot-1 winner FLIPS with the slot-0 choice.
    #[allow(clippy::identity_op)] // allow: the explicit +0/*1/>>0 terms document the lane/byte symmetry of the reference layout
    fn books() -> (Vec<u8>, Vec<u8>) {
        let mut pred = vec![0f32; V * R];
        pred[0] = 1.0; // tok 0: [1, 0]  (the anchor)
        pred[1 * R + 1] = 1.0; // tok 1: [0, 1]
        pred[2 * R] = 1.0; // tok 2: [1, 0]
        let mut succ = vec![0f32; V * R];
        succ[1 * R] = 2.0; // tok 1: [2, 0]
        succ[2 * R + 1] = 5.0; // tok 2: [0, 5]
        succ[3 * R + 1] = 3.0; // tok 3: [0, 3]
        succ[4 * R] = 10.0; // tok 4: [10, 0]
        (bf16(&pred), bf16(&succ))
    }

    #[test]
    fn selector_walk_is_a_chain_not_per_slot_argmax() {
        let (pred, succ) = books();
        // slot 0 candidates {1, 2}, slot 1 candidates {3, 4}; hproj all-ones.
        let cand: Vec<u32> = vec![1, 2, 3, 4];
        let hproj = vec![1.0f32; 2 * R];
        // Anchor 0 (pred [1,0]): slot 0 scores = <[1,0],succ> -> tok1: 2, tok2: 0
        // -> picks 1. Slot 1 must then walk from pred[1]=[0,1]: tok3 scores 3,
        // tok4 scores 0 -> picks 3. A mutation that seeds every slot from the ANCHOR
        // (pred[0]=[1,0]) scores tok3: 0 / tok4: 10 and picks 4 instead — the chain
        // IS the semantics (reference CandidateSelector.select: `predecessor` is the
        // previously CHOSEN candidate, seeded by anchor_ids).
        let path = dflash2_walk_greedy(&pred, &succ, V, R, K, &[0.0; 4], &cand, &hproj, 0, 2);
        assert_eq!(
            path,
            vec![1, 3],
            "walk must seed slot p from slot p-1's CHOSEN candidate \
             (z-lab model.py CandidateSelector.select)"
        );
    }

    #[test]
    fn selector_walk_unary_term_participates() {
        let (pred, succ) = books();
        let cand: Vec<u32> = vec![1, 2, 3, 4];
        let hproj = vec![1.0f32; 2 * R];
        // unary +10 on slot-0 candidate 2 overrides the bilinear 2-vs-0 margin;
        // the chain then walks from pred[2]=[1,0] and slot 1 flips to tok 4.
        let path = dflash2_walk_greedy(
            &pred,
            &succ,
            V,
            R,
            K,
            &[0.0, 10.0, 0.0, 0.0],
            &cand,
            &hproj,
            0,
            2,
        );
        assert_eq!(
            path,
            vec![2, 4],
            "score = unary + bilinear (reference: `unary[:, position] + einsum(...)`); \
             dropping the unary term picks tok 1 here"
        );
    }

    #[test]
    fn selector_walk_hidden_gate_participates() {
        let (pred, succ) = books();
        let cand: Vec<u32> = vec![1, 2, 3, 4];
        // hproj [0, .] zeroes the pred[0]=[1,0] gate for slot 0: tok1's bilinear 2
        // vanishes, and the unary tiebreak (+1 on tok2) decides. The chain from tok2
        // (pred [1,0]) with slot-1 hproj [1,1] then picks tok4 (10 vs 0).
        let hproj = vec![0.0f32, 1.0, 1.0, 1.0];
        let path = dflash2_walk_greedy(
            &pred,
            &succ,
            V,
            R,
            K,
            &[0.0, 1.0, 0.0, 0.0],
            &cand,
            &hproj,
            0,
            2,
        );
        assert_eq!(
            path,
            vec![2, 4],
            "the bilinear gate is pred_row .* HIDDEN_PROJECTION (reference: \
             `predecessor_codebook(predecessor) * hidden[:, position]`); ignoring \
             hproj leaves tok1's margin standing"
        );
    }

    #[test]
    fn dflash2_harvest_is_census_keyed() {
        // DFlash2 is mask-fill BY CONSTRUCTION (reference dflash_generate harvests
        // rows 1-verify_size:; card: "7 draft tokens per verification step").
        assert_eq!(
            DsparkHarvest::for_family_value(true, None, false),
            DsparkHarvest::Dflash
        );
        assert_eq!(
            DsparkHarvest::for_family_value(true, Some("dflash"), false),
            DsparkHarvest::Dflash
        );
        // The family key BEATS the strategy census: a (hypothetical) DFlash2 export
        // whose config also strategy-censuses dspark still harvests mask-fill.
        assert_eq!(
            DsparkHarvest::for_family_value(true, None, true),
            DsparkHarvest::Dflash
        );
        // An env override to the SHIFTED harvest contradicts the census — REFUSE,
        // never re-key (the postmortem's misalignment class in reverse).
        assert!(
            std::panic::catch_unwind(|| DsparkHarvest::for_family_value(
                true,
                Some("dspark"),
                false
            ))
            .is_err(),
            "MEMRA_DSPARK_HARVEST=dspark on a DFlash2 checkpoint must refuse"
        );
        // Non-DFlash2 checkpoints ride the strategy-keyed resolution (env wins).
        assert_eq!(
            DsparkHarvest::for_family_value(false, Some("dspark"), false),
            DsparkHarvest::Dspark
        );
        assert_eq!(
            DsparkHarvest::for_family_value(false, None, false),
            DsparkHarvest::Dflash
        );
        assert_eq!(
            DsparkHarvest::for_family_value(false, None, true),
            DsparkHarvest::Dspark,
            "unset env on a DSPARK-strategy export must keep the ratified census flip"
        );
    }

    // ============ SAMPLED ADMISSION (T>0) gates — lane/dspark-sampled-admission-20260820 =
    // The device kernels are oracled by sample_check (filter_stats/gumbel/residual arms);
    // these pin the HOST math the route ships — the selector's sampled walk, the accept
    // rule, and the round COMPOSITION (accept + residual + bonus must reproduce the target
    // distribution p exactly; a mis-composition leaves every kernel individually correct,
    // which is why the composition arm exists — sample_check arm 6's lesson).

    #[test]
    fn sampled_walk_tiny_temp_matches_greedy() {
        // T->0 continuity: at tiny temperature the candidate softmax concentrates on the
        // argmax and the sampled walk must reproduce the greedy chain token-for-token
        // (the frspec gate-(1) shape). Same fixture as the chain test.
        let (pred, succ) = books();
        let cand: Vec<u32> = vec![1, 2, 3, 4];
        let hproj = vec![1.0f32; 2 * R];
        let greedy = dflash2_walk_greedy(&pred, &succ, V, R, K, &[0.0; 4], &cand, &hproj, 0, 2);
        let mut u = || 0.5f32;
        let (path, q_chosen, q_rows) = dflash2_walk_sampled(
            &pred, &succ, V, R, K, &[0.0; 4], &cand, &hproj, 0, 2, 1e-6, &mut u,
        );
        assert_eq!(
            path, greedy,
            "tiny-T sampled walk must equal the greedy chain"
        );
        assert_eq!(q_rows.len(), 2 * K);
        for (p, &q) in path.iter().zip(&q_chosen) {
            let _ = p;
            assert!(
                q > 0.999,
                "tiny-T chosen-candidate prob must be ~1, got {q}"
            );
        }
    }

    #[test]
    fn sampled_walk_records_the_distribution_it_samples() {
        // The recorded q IS the proposal: per slot the q_rows sum to ~1, q_chosen is the
        // row value at the drawn candidate, and the CDF walk picks the candidate whose
        // cumulative bracket contains the uniform.
        let (pred, succ) = books();
        let cand: Vec<u32> = vec![1, 2, 3, 4];
        let hproj = vec![1.0f32; 2 * R];
        // slot-0 scores at anchor 0: tok1 = 2.0, tok2 = 0.0; at T=2.0 the softmax is
        // e^1/(e^1+e^0) ~= 0.731 for tok1.
        let q1 = (1f64.exp() / (1f64.exp() + 1.0)) as f32;
        for (u0, want0) in [(q1 - 0.01, 1u32), (q1 + 0.01, 2u32)] {
            let mut seq = vec![u0, 0.0f32].into_iter();
            let mut u = move || seq.next().unwrap();
            let (path, q_chosen, q_rows) = dflash2_walk_sampled(
                &pred, &succ, V, R, K, &[0.0; 4], &cand, &hproj, 0, 2, 2.0, &mut u,
            );
            assert_eq!(
                path[0], want0,
                "CDF walk must place u={u0} in the right candidate bracket"
            );
            let row0: f32 = q_rows[..K].iter().sum();
            assert!(
                (row0 - 1.0).abs() < 1e-5,
                "slot-0 q must sum to 1, got {row0}"
            );
            let ci = cand[..K].iter().position(|&c| c == path[0]).unwrap();
            assert_eq!(
                q_chosen[0], q_rows[ci],
                "q_chosen must be the recorded row prob of the drawn candidate"
            );
            assert!(
                (q_rows[0] - q1).abs() < 1e-4,
                "slot-0 tok1 prob must be softmax(scores/T), got {} want {q1}",
                q_rows[0]
            );
        }
    }

    #[test]
    fn sampled_walk_chains_the_drawn_candidate() {
        // The chain conditions on the DRAWN candidate, not the argmax: forcing the
        // low-prob slot-0 candidate (tok 2) flips slot 1's winner (tok 4 over tok 3),
        // exactly like the greedy chain test — a walk that seeds every slot from the
        // anchor (or the argmax) fails here.
        let (pred, succ) = books();
        let cand: Vec<u32> = vec![1, 2, 3, 4];
        let hproj = vec![1.0f32; 2 * R];
        let mut seq = vec![0.99f32, 0.01].into_iter();
        let mut u = move || seq.next().unwrap();
        let (path, _, _) = dflash2_walk_sampled(
            &pred, &succ, V, R, K, &[0.0; 4], &cand, &hproj, 0, 2, 2.0, &mut u,
        );
        assert_eq!(path[0], 2, "u=0.99 must draw the low-prob candidate");
        assert_eq!(
            path[1], 4,
            "slot 1 must walk from pred[2] (the DRAWN token), which scores tok4 at 10 \
             — chaining from the anchor or the argmax picks tok3"
        );
    }

    #[test]
    fn rejection_accept_walk_is_the_leviathan_rule() {
        // accept while u*q < p, strict, prefix-stop at the first reject.
        assert_eq!(
            rejection_accept_len(&[0.5, 0.5], &[0.5, 0.5], &[0.9, 0.9]),
            2
        );
        assert_eq!(
            rejection_accept_len(&[0.5, 0.5], &[0.5, 0.5], &[1.0, 0.0]),
            0
        );
        // u*q == p is a REJECT (strict <) — the frspec test byte-for-byte.
        assert_eq!(rejection_accept_len(&[0.25], &[0.5], &[0.5]), 0);
        // q == 0 with p > 0 accepts unconditionally (the skey exactness signature).
        assert_eq!(rejection_accept_len(&[1e-6], &[0.0], &[0.999]), 1);
        // prefix stop: slot 1 rejects, slot 2 never tested.
        assert_eq!(
            rejection_accept_len(&[0.9, 0.0, 0.9], &[0.1, 0.9, 0.1], &[0.5, 0.5, 0.5]),
            1
        );
    }

    // ---- round composition: the committed-token distribution must equal the target p ----
    // CPU mirror of the shipped rule for the FIRST post-anchor slot: draft x ~ q, accept
    // iff u*q(x) < p(x) (rejection_accept_len — the shipped fn), else commit a residual
    // sample ~ norm(max(0, p - q)). The marginal of the committed token is exactly p —
    // for ANY q — which is the whole correctness claim of the route's sampled admission.

    fn tv(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>() / 2.0
    }

    /// One composed trial with an injectable accept rule; returns the committed token.
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // allow: NaN must take this branch; !(a > b) is not a <= b under IEEE comparisons
    fn compose_once(
        p: &[f32],
        q: &[f32],
        u_draw: f32,
        u_accept: f32,
        u_resid: f32,
        invert_accept: bool,
        skip_q_in_residual: bool,
    ) -> usize {
        let n = p.len();
        // draft ~ q (CDF walk, the walk_sampled convention)
        let mut acc = 0f64;
        let mut x = n - 1;
        for (i, &qi) in q.iter().enumerate() {
            acc += qi as f64;
            if (u_draw as f64) < acc {
                x = i;
                break;
            }
        }
        let accepted = if invert_accept {
            !((u_accept as f64) * (q[x] as f64) < p[x] as f64)
        } else {
            rejection_accept_len(&p[x..=x], &q[x..=x], &[u_accept]) == 1
        };
        if accepted {
            return x;
        }
        // residual ~ norm(max(0, p - q)) (the device kernel's fixed-order CDF walk)
        let r: Vec<f64> = p
            .iter()
            .zip(q)
            .map(|(&pi, &qi)| {
                let qq = if skip_q_in_residual { 0.0 } else { qi as f64 };
                (pi as f64 - qq).max(0.0)
            })
            .collect();
        let total: f64 = r.iter().sum();
        let mut acc = 0f64;
        let target = u_resid as f64 * total;
        for (i, &ri) in r.iter().enumerate() {
            acc += ri;
            if acc >= target && ri > 0.0 {
                return i;
            }
        }
        n - 1
    }

    fn compose_tv(q: &[f32], invert_accept: bool, skip_q_in_residual: bool) -> f64 {
        // target p: a spread-out 8-token distribution
        let p: Vec<f32> = vec![0.30, 0.22, 0.15, 0.12, 0.09, 0.06, 0.04, 0.02];
        let trials = 200_000usize;
        let mut counts = [0f64; V];
        for t in 0..trials {
            // three independent uniforms per trial off the host Philox stream
            let u_draw = crate::spec::host_u01(7, (t * 3) as u32);
            let u_accept = crate::spec::host_u01(7, (t * 3 + 1) as u32);
            let u_resid = crate::spec::host_u01(7, (t * 3 + 2) as u32);
            counts[compose_once(
                &p,
                q,
                u_draw,
                u_accept,
                u_resid,
                invert_accept,
                skip_q_in_residual,
            )] += 1.0;
        }
        let emp: Vec<f64> = counts.iter().map(|c| c / trials as f64).collect();
        let pf: Vec<f64> = p.iter().map(|&v| v as f64).collect();
        tv(&emp, &pf)
    }

    #[test]
    fn sampled_round_composition_matches_the_target() {
        // Monte-Carlo floor at 200k draws over 8 tokens ~ 0.004 TV; bound 0.01.
        // (a) full-vocab q (the Rows families' shape), far from p;
        let q_rows: Vec<f32> = vec![0.02, 0.04, 0.06, 0.09, 0.12, 0.15, 0.22, 0.30];
        // (b) SPARSE candidate-set q (the DFlash2 selector shape: support on 2 of 8).
        let q_sparse: Vec<f32> = vec![0.0, 0.7, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0];
        for (name, q) in [("rows", &q_rows), ("sparse", &q_sparse)] {
            let d = compose_tv(q, false, false);
            assert!(
                d < 0.01,
                "composition[{name}]: committed-token distribution must equal p \
                 (TV {d:.4} >= 0.01)"
            );
        }
    }

    #[test]
    fn composition_teeth_inverted_accept_fails() {
        // DECISIVE teeth: the same harness with the accept inequality inverted must
        // MISS the target — otherwise the composition gate is vacuous.
        let q: Vec<f32> = vec![0.02, 0.04, 0.06, 0.09, 0.12, 0.15, 0.22, 0.30];
        let d = compose_tv(&q, true, false);
        assert!(
            d > 0.05,
            "inverted accept rule must fail the composition bound (TV {d:.4})"
        );
    }

    #[test]
    fn composition_teeth_residual_without_q_fails() {
        // Sampling the reject slot from p instead of norm(max(0, p-q)) double-counts
        // the overlap mass min(p,q) — the committed distribution leaves p.
        let q: Vec<f32> = vec![0.0, 0.7, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0];
        let d = compose_tv(&q, false, true);
        assert!(
            d > 0.05,
            "residual that skips the q subtraction must fail the bound (TV {d:.4})"
        );
    }

    // ---- PENALIZED round composition (lane/dspark-penalized-sampled-20260821) ----
    // Multi-slot rounds where the penalty state EVOLVES within the round. The base trunk
    // logits are state-independent, so ALL context dependence flows through penalties —
    // the sharpest fixture for "verify row j's target is penalized by the tokens accepted
    // before j in the same round", and the proposal concentrates on ONE token, so the
    // dominant drafted block is a self-hit (a drafted token penalizing its own successor
    // — the within-round case a frozen round-start window cannot see). The reference is
    // EXACT (analytic chain p1(a)·p2(b|a), the plain sampler's semantics); the spec arm
    // is the shipped round rule — chain draw from q, `rejection_accept_len`, residual
    // norm(max(0, p−q)) at the reject slot, bonus from the one-past row on full accept —
    // with per-slot penalized p (mirroring penalize_logits_rows_inc_f32's window rule).

    const PV: usize = 6;
    const PEN_REP: f32 = 1.6;
    const PEN_FREQ: f32 = 0.8;
    const PEN_PRESENT: f32 = 1.2;

    fn pen_base() -> Vec<f32> {
        vec![1.5, 0.8, 0.3, -0.2, -0.7, -1.2]
    }

    /// The proposal: heavy on token 0 so drafted blocks repeat it (the self-hit case).
    fn pen_q() -> Vec<f32> {
        vec![0.85, 0.06, 0.04, 0.03, 0.01, 0.01]
    }

    /// CPU mirror of penalize_logits_f32 / the plain sampler's apply_penalties: first
    /// occurrence does the whole adjustment, cnt = occurrences in the window, rep
    /// divides positive logits and multiplies negative ones.
    fn pen_apply(logits: &mut [f32], window: &[u32]) {
        let mut seen: Vec<u32> = Vec::new();
        for &id in window {
            if seen.contains(&id) {
                continue;
            }
            seen.push(id);
            let cnt = window.iter().filter(|&&h| h == id).count() as f32;
            let v = &mut logits[id as usize];
            if *v > 0.0 {
                *v /= PEN_REP;
            } else {
                *v *= PEN_REP;
            }
            *v -= PEN_FREQ * cnt + PEN_PRESENT;
        }
    }

    /// Penalized target at history `window` (temp 1.0, no truncation filters — those are
    /// orthogonal and covered by the unpenalized composition tests + kernel oracles).
    fn pen_target(window: &[u32]) -> Vec<f64> {
        let mut l = pen_base();
        pen_apply(&mut l, window);
        let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let ex: Vec<f64> = l.iter().map(|&v| ((v as f64) - mx).exp()).collect();
        let z: f64 = ex.iter().sum();
        ex.iter().map(|v| v / z).collect()
    }

    /// Which penalty-arm mutation the harness runs — `None` is the shipped rule.
    #[derive(Clone, Copy, PartialEq)]
    enum PenMutation {
        None,
        /// All rows (walk + bonus) penalized with the ROUND-START window only — the
        /// within-round update dropped (the frspec per-round posture; what a flat
        /// `penalize_logits_rows` launch would ship).
        FrozenWindow,
        /// Reject-slot residual computed from the UNPENALIZED p (a raw-tlogits column
        /// copy instead of the penalized buffer).
        UnpenalizedResidual,
        /// Full-accept bonus drawn from the UNPENALIZED one-past row.
        UnpenalizedBonus,
    }

    /// Emit `want` committed tokens through spec rounds of `k` drafts (the shipped round
    /// rule, penalty-aware) and return them. `hist0` = the pre-stream window (the prompt
    /// seed); uniforms come off the injected stream.
    fn pen_round_stream(
        hist0: &[u32],
        k: usize,
        want: usize,
        mutation: PenMutation,
        next_u: &mut dyn FnMut() -> f32,
    ) -> Vec<u32> {
        let q = pen_q();
        let mut hist: Vec<u32> = hist0.to_vec();
        let mut committed: Vec<u32> = Vec::new();
        while committed.len() < want {
            // draft k tokens ~ q (fixed-order CDF walk, the walk_sampled convention)
            let drafted: Vec<u32> = (0..k)
                .map(|_| {
                    let u = next_u() as f64;
                    let mut acc = 0f64;
                    let mut bi = 0usize;
                    for (i, &qi) in q.iter().enumerate() {
                        acc += qi as f64;
                        if u < acc {
                            bi = i;
                            break;
                        }
                    }
                    bi as u32
                })
                .collect();
            // per-slot penalized p at the drafted ids (row j's window = hist ++ drafted[..j])
            let pj: Vec<f32> = (0..k)
                .map(|j| {
                    let win: Vec<u32> = if mutation == PenMutation::FrozenWindow {
                        hist.clone()
                    } else {
                        hist.iter()
                            .copied()
                            .chain(drafted[..j].iter().copied())
                            .collect()
                    };
                    pen_target(&win)[drafted[j] as usize] as f32
                })
                .collect();
            let qj: Vec<f32> = drafted.iter().map(|&d| q[d as usize]).collect();
            let us: Vec<f32> = (0..k).map(|_| next_u()).collect();
            let m = rejection_accept_len(&pj, &qj, &us);
            committed.extend_from_slice(&drafted[..m]);
            hist.extend_from_slice(&drafted[..m]);
            let next: u32 = if m == k {
                // bonus ~ p at the one-past row (window carries the WHOLE drafted block)
                let win: Vec<u32> = if matches!(
                    mutation,
                    PenMutation::FrozenWindow | PenMutation::UnpenalizedBonus
                ) {
                    if mutation == PenMutation::UnpenalizedBonus {
                        Vec::new() // raw row: no penalties at all
                    } else {
                        hist[..hist.len() - m].to_vec() // round-start window
                    }
                } else {
                    hist.clone()
                };
                let p = pen_target(&win);
                let u = next_u() as f64;
                let mut acc = 0f64;
                let mut bi = PV - 1;
                for (i, &pi) in p.iter().enumerate() {
                    acc += pi;
                    if u < acc {
                        bi = i;
                        break;
                    }
                }
                bi as u32
            } else {
                // residual ~ norm(max(0, p_m − q)) at the reject slot's state
                let win: Vec<u32> = match mutation {
                    PenMutation::UnpenalizedResidual => Vec::new(),
                    PenMutation::FrozenWindow => hist[..hist.len() - m].to_vec(),
                    _ => hist.clone(),
                };
                let p = pen_target(&win);
                let r: Vec<f64> = p
                    .iter()
                    .zip(&q)
                    .map(|(&pi, &qi)| (pi - qi as f64).max(0.0))
                    .collect();
                let total: f64 = r.iter().sum();
                let target = next_u() as f64 * total;
                let mut acc = 0f64;
                let mut bi = PV - 1;
                for (i, &ri) in r.iter().enumerate() {
                    acc += ri;
                    if acc >= target && ri > 0.0 {
                        bi = i;
                        break;
                    }
                }
                bi as u32
            };
            committed.push(next);
            hist.push(next);
        }
        committed.truncate(want);
        committed
    }

    /// Joint TV of the spec arm's first two committed tokens vs the EXACT penalized
    /// chain p1(a)·p2(b|a) — the plain sampler's distribution over the same two steps.
    fn pen_compose_tv(hist0: &[u32], k: usize, mutation: PenMutation) -> f64 {
        let trials = 300_000usize;
        let mut counts = vec![0f64; PV * PV];
        for t in 0..trials {
            // stride 64: a k<=2 round consumes <=2k+1 uniforms, <=2 rounds per trial
            let mut ctr = (t as u32) * 64;
            let mut next_u = move || {
                let u = crate::spec::host_u01(11, ctr);
                ctr = ctr.wrapping_add(1);
                u
            };
            let s = pen_round_stream(hist0, k, 2, mutation, &mut next_u);
            counts[s[0] as usize * PV + s[1] as usize] += 1.0;
        }
        let p1 = pen_target(hist0);
        let mut tv = 0f64;
        for a in 0..PV {
            let mut w: Vec<u32> = hist0.to_vec();
            w.push(a as u32);
            let p2 = pen_target(&w);
            for b in 0..PV {
                let refp = p1[a] * p2[b];
                tv += (counts[a * PV + b] / trials as f64 - refp).abs();
            }
        }
        tv / 2.0
    }

    #[test]
    fn penalized_round_composition_matches_the_penalized_chain() {
        // MC floor at 300k trials over 36 cells ~ 0.004 TV; bound 0.01. Fixture (a):
        // k=2, empty prompt window — the drafted pair (0,0) dominates, so slot 2's
        // accept is the SELF-HIT case (its own predecessor was drafted this round).
        // Fixture (b): k=1, prompt window [1,1] — the bonus is the successor of a
        // same-round accepted draft, and cnt>1 exercises the freq×count path.
        for (name, hist0, k) in [
            ("k2-selfhit", vec![], 2usize),
            ("k1-bonus-successor", vec![1u32, 1u32], 1usize),
        ] {
            let d = pen_compose_tv(&hist0, k, PenMutation::None);
            eprintln!("penalized composition[{name}]: TV {d:.4} (bound 0.01)");
            assert!(
                d < 0.01,
                "penalized composition[{name}]: committed-token distribution must equal \
                 the penalized chain (TV {d:.4} >= 0.01)"
            );
        }
    }

    #[test]
    fn penalized_composition_teeth_frozen_window_fails() {
        // DECISIVE teeth: penalizing every verify row with the ROUND-START window —
        // dropping the within-round penalty update, i.e. a flat penalize_logits_rows
        // launch where the route ships penalize_logits_rows_inc — must MISS the
        // penalized chain, or the composition gate cannot see the one thing this lane
        // adds over the frozen-window prior art.
        let d = pen_compose_tv(&[], 2, PenMutation::FrozenWindow);
        eprintln!("penalized teeth[frozen-window]: TV {d:.4} (must exceed 0.05)");
        assert!(
            d > 0.05,
            "within-round penalty update dropped (frozen round-start window) must FAIL \
             the composition bound (TV {d:.4})"
        );
    }

    #[test]
    fn penalized_composition_teeth_unpenalized_residual_fails() {
        // The reject-slot residual must read the PENALIZED column: a raw-tlogits column
        // copy (p_raw − q) commits from the wrong measure. Non-empty prompt window so
        // even round-start reject slots hit the mutation (an empty-window fixture only
        // sees it on within-round rejects and the margin thins to ~0.055).
        let d = pen_compose_tv(&[1, 1], 2, PenMutation::UnpenalizedResidual);
        eprintln!("penalized teeth[unpenalized-residual]: TV {d:.4} (must exceed 0.05)");
        assert!(
            d > 0.05,
            "residual computed from the unpenalized p must FAIL the composition bound \
             (TV {d:.4})"
        );
    }

    #[test]
    fn penalized_composition_teeth_unpenalized_bonus_fails() {
        // The full-accept bonus row must carry the whole drafted block in its window:
        // a raw one-past row draw commits the unpenalized measure right after a
        // same-round accept.
        let d = pen_compose_tv(&[1, 1], 1, PenMutation::UnpenalizedBonus);
        eprintln!("penalized teeth[unpenalized-bonus]: TV {d:.4} (must exceed 0.05)");
        assert!(
            d > 0.05,
            "bonus drawn from the unpenalized one-past row must FAIL the composition \
             bound (TV {d:.4})"
        );
    }
}

#[cfg(test)]
mod dspark_harvest_tests {
    use super::{DsparkHarvest, DsparkVtPolicy, dspark_accept_prefix, dspark_strategy_census};

    const B: usize = 7; // q38 arm-a block_size

    #[test]
    fn dspark_strategy_requires_shifted_harvest() {
        let h = DsparkHarvest::Dspark;
        assert_eq!(
            h.first_row(),
            0,
            "DSPARK-strategy checkpoints (SpecForge OnlineDSparkModel, \
             training.strategy=dspark — the q38 arm-a export) supervise ALL rows with \
             SHIFTED labels: label_offsets = arange(1, block_size+1), i.e. the ANCHOR \
             row's output is draft 1 (specforge/algorithms/common/\
             dflash_family_model.py:816; sglang v0.5.17 dspark_draft.py:248,260). \
             Harvesting from row 1 re-opens the DSPARK-POSTMORTEM-20260820 slot \
             misalignment (accept 2.9 -> 1.43)."
        );
        assert_eq!(
            h.n_drafts(B),
            B,
            "DSpark harvests gamma = block_size drafts per round (sglang \
             dspark_config.py:269, verify_num_draft_tokens = gamma+1); b-1 is the \
             DFlash mask-fill count and drops the best-trained slot \
             (DSPARK-POSTMORTEM-20260820.md §3-H1)."
        );
        for row in 0..B {
            assert_eq!(
                h.trained_offset_of_row(row),
                row + 1,
                "OnlineDSparkModel trains row k to predict anchor+k+1 \
                 (dflash_family_model.py:816); a same-position (mask-fill) mapping \
                 here verifies every slot one position early — the postmortem's \
                 collapse."
            );
        }
    }

    #[test]
    fn dflash_strategy_keeps_mask_fill_harvest() {
        // Guards the reverse mutation: z-lab dflash checkpoints (the gemma arm) are
        // mask-fill — row k FILLS anchor+k, the anchor row is loss-excluded
        // (dflash_family_model.py:453-472). Shifting THEM would break the gemma arm.
        let h = DsparkHarvest::Dflash;
        assert_eq!(h.first_row(), 1, "DFlash drafts start at mask row 1");
        assert_eq!(h.n_drafts(B), B - 1, "DFlash harvests block_size-1 drafts");
        for row in 1..B {
            assert_eq!(h.trained_offset_of_row(row), row);
        }
    }

    #[test]
    fn every_candidate_verifies_the_position_its_row_was_trained_for() {
        // The round's invariant: draft candidate i (1-based; verified against the
        // trunk's prediction for anchor+i) is filled from drafter output row
        // first_row + i - 1. Alignment == that row was TRAINED for offset i.
        for h in [DsparkHarvest::Dflash, DsparkHarvest::Dspark] {
            for i in 1..=h.n_drafts(B) {
                let row = h.first_row() + i - 1;
                assert_eq!(
                    h.trained_offset_of_row(row),
                    i,
                    "{h:?}: candidate {i} rides row {row}, which is trained for \
                     offset {} — harvest misaligned",
                    h.trained_offset_of_row(row)
                );
            }
        }
    }

    #[test]
    fn env_seam_parses_and_refuses() {
        assert_eq!(
            DsparkHarvest::from_env_value(None),
            DsparkHarvest::Dflash,
            "the ENV-ONLY parser keeps the historical arm; the ratified strategy-keyed \
             default lives in resolve_value (checkpoint census), not here"
        );
        assert_eq!(
            DsparkHarvest::from_env_value(Some("dspark")),
            DsparkHarvest::Dspark
        );
        assert_eq!(
            DsparkHarvest::from_env_value(Some("dflash")),
            DsparkHarvest::Dflash
        );
        assert!(
            std::panic::catch_unwind(|| DsparkHarvest::from_env_value(Some("shifted"))).is_err(),
            "unknown harvest values must REFUSE, not default"
        );
        assert_eq!(
            DsparkHarvest::from_name("dspark"),
            Some(DsparkHarvest::Dspark)
        );
        assert_eq!(
            DsparkHarvest::from_name("dflash"),
            Some(DsparkHarvest::Dflash)
        );
        assert_eq!(DsparkHarvest::from_name("mask-fill"), None);
    }

    /// The owner-ratified default flips (2026-08-20). Each assertion names its
    /// evidence; mutating either resolve back to the old default fails these.
    #[test]
    fn ratified_default_harvest_is_strategy_keyed() {
        // DSPARK-strategy checkpoint + unset env = the shifted harvest (B1: accept
        // 1.38->2.41 agentic / 1.53->3.66 math, E2E ALL EXACT x5, interleaved x5).
        assert_eq!(
            DsparkHarvest::resolve_value(None, true),
            DsparkHarvest::Dspark,
            "owner-ratified 2026-08-20: unset env defaults a DSPARK-strategy \
             checkpoint to the shifted harvest (DSPARK-POSTMORTEM-20260820.md B1)"
        );
        // mask-fill checkpoint + unset env = the historical arm, byte-identical.
        assert_eq!(
            DsparkHarvest::resolve_value(None, false),
            DsparkHarvest::Dflash
        );
        assert_eq!(
            DsparkHarvest::resolve_value(Some(""), false),
            DsparkHarvest::Dflash
        );
        // Explicit env overrides the census in BOTH directions (the A/B seam).
        assert_eq!(
            DsparkHarvest::resolve_value(Some("dflash"), true),
            DsparkHarvest::Dflash
        );
        assert_eq!(
            DsparkHarvest::resolve_value(Some("dspark"), false),
            DsparkHarvest::Dspark
        );
        // Unknown values still REFUSE through the resolve path.
        assert!(
            std::panic::catch_unwind(|| DsparkHarvest::resolve_value(Some("shifted"), true))
                .is_err()
        );
    }

    #[test]
    fn strategy_census_reads_the_checkpoint_not_the_env() {
        // The q38 arm-a export shape: both signals present.
        let q38 = r#"{"architectures": ["Qwen3DSparkModel"], "block_size": 7,
            "dflash_config": {"projector_type": "dspark", "markov_rank": 256}}"#;
        assert!(dspark_strategy_census(q38));
        // Either signal alone suffices.
        assert!(dspark_strategy_census(
            r#"{"architectures": ["Qwen3DSparkModel"]}"#
        ));
        assert!(dspark_strategy_census(
            r#"{"dflash_config": {"projector_type": "dspark"}}"#
        ));
        // A mask-fill DFlash export carries neither -> historical default.
        let dflash = r#"{"architectures": ["Qwen3DFlashModel"],
            "dflash_config": {"attention_mode": "gqa"}}"#;
        assert!(!dspark_strategy_census(dflash));
        assert!(!dspark_strategy_census("{}"));
    }

    #[test]
    fn dflash2_default_vt_is_selector_cumprod_tau_quarter() {
        assert_eq!(
            DsparkVtPolicy::resolve_for_draft_value(None, None, None, false, true),
            DsparkVtPolicy::Confidence {
                tau: DsparkVtPolicy::DFLASH2_DEFAULT_TAU
            },
            "head-less DFlash2 defaults to cumulative selector-q tau=0.25"
        );
        assert_eq!(
            DsparkVtPolicy::resolve_for_draft_value(None, Some("0.35"), None, false, true),
            DsparkVtPolicy::Confidence { tau: 0.35 }
        );
        assert_eq!(
            DsparkVtPolicy::resolve_for_draft_value(Some("confidence"), None, None, false, true),
            DsparkVtPolicy::Confidence {
                tau: DsparkVtPolicy::DFLASH2_DEFAULT_TAU
            }
        );
        assert_eq!(
            DsparkVtPolicy::resolve_for_draft_value(
                Some("confidence-slot"),
                None,
                None,
                false,
                true
            ),
            DsparkVtPolicy::ConfidenceSlot { tau: 0.5 }
        );
        assert_eq!(
            DsparkVtPolicy::resolve_for_draft_value(None, None, Some("0"), false, true),
            DsparkVtPolicy::Ladder,
            "ADAPT=0 keeps fixed-window ladder-family arm on DFlash2"
        );
        assert_eq!(
            DsparkVtPolicy::resolve_for_draft_value(Some("ladder"), None, None, false, true),
            DsparkVtPolicy::Ladder,
            "explicit ladder rollback seam works on DFlash2"
        );
        // External accept-rate head keeps priority over DFlash2 selector-q when both exist.
        assert_eq!(
            DsparkVtPolicy::resolve_for_draft_value(None, None, None, true, true),
            DsparkVtPolicy::ConfidenceSlot { tau: 0.5 }
        );
        // Neither head nor DFlash2 still resolves to Ladder.
        assert_eq!(
            DsparkVtPolicy::resolve_for_draft_value(None, None, None, false, false),
            DsparkVtPolicy::Ladder
        );
        assert_eq!(
            DsparkVtPolicy::resolve_for_draft_value(Some(""), None, None, false, true),
            DsparkVtPolicy::Confidence {
                tau: DsparkVtPolicy::DFLASH2_DEFAULT_TAU
            },
            "empty MEMRA_DSPARK_VT behaves identically to unset on DFlash2"
        );
        assert_eq!(
            DsparkVtPolicy::resolve_for_draft_value(Some("confidence"), None, None, true, true),
            DsparkVtPolicy::Confidence { tau: 0.5 }
        );
        // Hardware profile gating: packages that have not adopted DFlash2 selector-q keep Ladder
        // by default while preserving explicit MEMRA_DSPARK_VT=confidence for A/B measurement.
        assert_eq!(
            DsparkVtPolicy::resolve_for_profile_value(
                None,
                None,
                None,
                false,
                true,
                memra_profile::Dflash2VerifyWindowPolicy::Ladder,
            ),
            DsparkVtPolicy::Ladder
        );
        assert_eq!(
            DsparkVtPolicy::resolve_for_profile_value(
                Some("confidence"),
                None,
                None,
                false,
                true,
                memra_profile::Dflash2VerifyWindowPolicy::Ladder,
            ),
            DsparkVtPolicy::Confidence {
                tau: DsparkVtPolicy::DFLASH2_DEFAULT_TAU
            }
        );
        assert_eq!(
            DsparkVtPolicy::resolve_for_profile_value(
                None,
                None,
                None,
                false,
                true,
                memra_profile::Dflash2VerifyWindowPolicy::selector_q_025(),
            ),
            DsparkVtPolicy::Confidence {
                tau: DsparkVtPolicy::DFLASH2_DEFAULT_TAU
            }
        );
        // Invalid tau under unset DFlash2 default and contradictory ADAPT=0 refuse loudly.
        for bad in ["0", "1", "1.5", "-0.1", "nan", "bad"] {
            assert!(
                std::panic::catch_unwind(|| DsparkVtPolicy::resolve_for_draft_value(
                    None,
                    Some(bad),
                    None,
                    false,
                    true
                ))
                .is_err(),
                "invalid MEMRA_DSPARK_VT_TAU={bad} must refuse under DFlash2 default"
            );
        }
        for mode in ["confidence", "confidence-slot"] {
            assert!(
                std::panic::catch_unwind(|| DsparkVtPolicy::resolve_for_draft_value(
                    Some(mode),
                    None,
                    Some("0"),
                    false,
                    true
                ))
                .is_err()
            );
        }
    }

    #[test]
    fn dflash2_selector_vt_sizing_and_sampled_max_probs() {
        use super::{
            dflash2_sampled_max_probs, dflash2_selector_cum_vt, dflash2_selector_slot_vt,
            dflash2_walk_sampled,
        };
        // High-confidence streak keeps full block; vt_cap=2 (and <2) never panics.
        assert_eq!(dflash2_selector_cum_vt(&[0.98; 7], 0.25, 8), 8);
        assert_eq!(dflash2_selector_cum_vt(&[0.98; 7], 0.25, 5), 5);
        assert_eq!(dflash2_selector_cum_vt(&[0.98; 7], 0.25, 2), 2);
        assert_eq!(dflash2_selector_cum_vt(&[0.98; 7], 0.25, 1), 2);
        // Low-confidence first slot and empty input hit floor=2 (anchor + 1 draft).
        assert_eq!(dflash2_selector_cum_vt(&[0.2, 0.99, 0.99], 0.25, 8), 2);
        assert_eq!(dflash2_selector_cum_vt(&[], 0.25, 8), 2);
        // Exact == tau boundary keeps the slot; strictly below tau stops.
        assert_eq!(dflash2_selector_cum_vt(&[0.5, 0.5], 0.25, 8), 3);
        // Cumprod survival stops once product falls under tau:
        // 0.8 (0.80 >= 0.25), 0.7 (0.56 >= 0.25), 0.5 (0.28 >= 0.25), 0.8 (0.224 < 0.25) -> 3 kept -> vt=4.
        let probs = [0.8f32, 0.7, 0.5, 0.8, 0.99];
        assert_eq!(dflash2_selector_cum_vt(&probs, 0.25, 8), 4);
        assert_eq!(
            DsparkVtPolicy::Confidence { tau: 0.25 }.size_window_probs(&probs, 8),
            Some(4)
        );
        // Per-slot threshold boundary, floor, empty, and cap behavior.
        assert_eq!(dflash2_selector_slot_vt(&[0.9, 0.6, 0.4, 0.95], 0.5, 8), 3);
        assert_eq!(dflash2_selector_slot_vt(&[0.5, 0.5], 0.5, 8), 3);
        assert_eq!(dflash2_selector_slot_vt(&[0.1, 0.99], 0.5, 8), 2);
        assert_eq!(dflash2_selector_slot_vt(&[], 0.5, 8), 2);
        assert_eq!(dflash2_selector_slot_vt(&[0.99; 7], 0.5, 2), 2);
        assert_eq!(
            DsparkVtPolicy::ConfidenceSlot { tau: 0.5 }
                .size_window_probs(&[0.9, 0.6, 0.4, 0.95], 8),
            Some(3)
        );
        assert_eq!(DsparkVtPolicy::Ladder.size_window_probs(&probs, 8), None);
        // Sampled max-prob helper extracts row peak and refuses shape mismatches.
        let q_rows = [0.1f32, 0.7, 0.2, 0.05, 0.05, 0.9];
        assert_eq!(dflash2_sampled_max_probs(&q_rows, 2, 3), vec![0.7, 0.9]);
        assert!(std::panic::catch_unwind(|| dflash2_sampled_max_probs(&q_rows, 2, 4)).is_err());

        // Pre-sample independence check: fixing slot 0's uniform draw while varying slot 1's
        // uniform draw changes slot 1's sampled token without altering max_probs[0..=1] or
        // the decision of whether slot 1 enters verify (vt >= 3).
        let (v, r, k, nd) = (4usize, 2usize, 2usize, 2usize);
        let one_bf16 = ((1.0f32.to_bits() >> 16) as u16).to_le_bytes();
        let pred = one_bf16.repeat(v * r);
        let succ = one_bf16.repeat(v * r);
        let unary = [2.0f32, 0.0, 0.2, 0.0];
        let cand = [0u32, 1, 2, 3];
        let hproj = [0.0f32; 4];
        let mut u_low = [0.05f32, 0.05].into_iter();
        let (path_a, _, q_rows_a) = dflash2_walk_sampled(
            &pred,
            &succ,
            v,
            r,
            k,
            &unary,
            &cand,
            &hproj,
            0,
            nd,
            1.0,
            &mut || u_low.next().unwrap(),
        );
        let mut u_high = [0.05f32, 0.95].into_iter();
        let (path_b, _, q_rows_b) = dflash2_walk_sampled(
            &pred,
            &succ,
            v,
            r,
            k,
            &unary,
            &cand,
            &hproj,
            0,
            nd,
            1.0,
            &mut || u_high.next().unwrap(),
        );
        assert_eq!(path_a[0], path_b[0], "same slot-0 draw");
        assert_ne!(path_a[1], path_b[1], "distinct slot-1 draw");
        let mp_a = dflash2_sampled_max_probs(&q_rows_a, nd, k);
        let mp_b = dflash2_sampled_max_probs(&q_rows_b, nd, k);
        assert_eq!(mp_a, mp_b, "slot-1 draw cannot alter pre-sample max_probs");
        assert_eq!(
            DsparkVtPolicy::Confidence { tau: 0.25 }.size_window_probs(&mp_a, 8),
            DsparkVtPolicy::Confidence { tau: 0.25 }.size_window_probs(&mp_b, 8),
        );
    }

    #[test]
    fn ratified_default_vt_is_confidence_slot_tau_half() {
        // Head-carrying checkpoint + unset env = confidence-slot tau=.5 (H4 cell 3:
        // the tau ladder's knee; cell 2: 93.9%/97.7% of fixed-8 accept at wall >=
        // the reactive ladder, exactness 11/11 ALL EXACT).
        assert_eq!(
            DsparkVtPolicy::resolve_value(None, None, None, true),
            DsparkVtPolicy::ConfidenceSlot { tau: 0.5 },
            "owner-ratified 2026-08-20: unset MEMRA_DSPARK_VT defaults to \
             confidence-slot tau=.5 on a head-carrying checkpoint (H4 cells 2-3)"
        );
        // tau env still steers the default arm (and a bad tau still refuses).
        assert_eq!(
            DsparkVtPolicy::resolve_value(None, Some("0.35"), None, true),
            DsparkVtPolicy::ConfidenceSlot { tau: 0.35 }
        );
        assert!(
            std::panic::catch_unwind(|| DsparkVtPolicy::resolve_value(
                None,
                Some("nan-ish"),
                None,
                true
            ))
            .is_err()
        );
        // Census: no accept-rate head -> nothing to schedule with -> ladder.
        assert_eq!(
            DsparkVtPolicy::resolve_value(None, None, None, false),
            DsparkVtPolicy::Ladder
        );
        // MEMRA_DFLASH_ADAPT=0 is an explicit fixed-window request: honored.
        assert_eq!(
            DsparkVtPolicy::resolve_value(None, None, Some("0"), true),
            DsparkVtPolicy::Ladder
        );
        // Explicit values keep their exact prior semantics through resolve.
        assert_eq!(
            DsparkVtPolicy::resolve_value(Some("ladder"), None, None, true),
            DsparkVtPolicy::Ladder
        );
        assert_eq!(
            DsparkVtPolicy::resolve_value(Some("confidence"), Some("0.35"), None, true),
            DsparkVtPolicy::Confidence { tau: 0.35 }
        );
        // Explicit confidence mode with ADAPT=0 stays a refusal.
        assert!(
            std::panic::catch_unwind(|| DsparkVtPolicy::resolve_value(
                Some("confidence-slot"),
                None,
                Some("0"),
                true
            ))
            .is_err()
        );
    }

    /// End-to-end alignment fixture in miniature: a mock drafter whose row r argmaxes
    /// to token BASE + (its trained offset under the DSPARK strategy), and a mock trunk
    /// whose prediction for anchor+j is BASE + j. The DSpark harvest accepts the whole
    /// block; feeding the same drafter through the mask-fill harvest accepts ZERO —
    /// the postmortem's collapse reproduced as pure logic.
    #[test]
    fn dspark_trained_rows_through_mask_fill_harvest_accept_nothing() {
        const BASE: u32 = 1000;
        let anchor: u32 = BASE; // token at the round anchor position (offset 0)
        // trunk verify argmaxes: vam[j] = prediction for anchor offset j+1
        let vam: Vec<u32> = (1..=B as u32 + 1).map(|j| BASE + j).collect();
        // drafter rows trained under the DSPARK strategy: row r predicts offset r+1
        let dspark_trained_row_argmax =
            |r: usize| BASE + DsparkHarvest::Dspark.trained_offset_of_row(r) as u32;

        // Correct (shifted) harvest: candidate i <- row i-1.
        let h = DsparkHarvest::Dspark;
        let mut cand = vec![anchor];
        for i in 1..=h.n_drafts(B) {
            cand.push(dspark_trained_row_argmax(h.first_row() + i - 1));
        }
        let vt = h.n_drafts(B) + 1;
        assert_eq!(
            dspark_accept_prefix(&cand, &vam, vt),
            vt - 1,
            "aligned harvest must accept the full block"
        );

        // Mask-fill harvest of the SAME dspark-trained drafter: candidate i <- row i,
        // which was trained for offset i+1 — every slot one position late.
        let wrong = DsparkHarvest::Dflash;
        let mut cand_wrong = vec![anchor];
        for i in 1..=wrong.n_drafts(B) {
            cand_wrong.push(dspark_trained_row_argmax(wrong.first_row() + i - 1));
        }
        let vt_wrong = wrong.n_drafts(B) + 1;
        assert_eq!(
            dspark_accept_prefix(&cand_wrong, &vam, vt_wrong),
            0,
            "mask-fill harvest of a dspark-trained drafter verifies every slot against \
             a position the row was not trained for (DSPARK-POSTMORTEM-20260820.md)"
        );
    }
}

// ================= Verify-window policy gate (CPU; H4, DSPARK-POSTMORTEM-20260820.md) ===
// Pins the confidence-vt semantics as logic the round consumes: cumprod survival over
// sigmoid scores, thresholded, anchor + kept drafts, floor 2 / cap vt_cap — and the env
// seam's refuse-on-ambiguity. Mutating the policy (per-slot threshold instead of
// survival, off-by-one on the anchor, silent unknown-value fallback) fails HERE.
#[cfg(test)]
mod dflash_tap_oracle_tests {
    use super::{Digest, RingPlan, Sha256, TapBatchCarry, TapBatchOp, hash_f32_bits, ring_plan};

    #[test]
    fn production_carry_preserves_whole_buffer_batches_across_chunks_and_boundary() {
        for rows in [
            16, 255, 256, 257, 4080, 4095, 4096, 4097, 4111, 4112, 8193, 32708, 32760,
        ] {
            for pos0 in [0, 32672] {
                for cut in [None, Some(160), Some(32672), Some(32736)] {
                    if cut.is_some_and(|cut| cut >= rows) {
                        continue;
                    }
                    let source: Vec<[usize; 3]> =
                        (pos0..pos0 + rows).map(|r| [r, r ^ 0x5a5a, !r]).collect();
                    let expected: Vec<_> = source
                        .chunks(256)
                        .enumerate()
                        .map(|(i, batch)| (pos0 + i * 256, batch.to_vec()))
                        .collect();
                    let mut carry = TapBatchCarry::new(rows, pos0);
                    let mut batch = vec![[0; 3]; carry.capacity];
                    let mut emitted = Vec::new();
                    let (mut base, mut physical_rows) = (pos0, 640);
                    let mut ring = Vec::new();
                    let mut compactions = 0;
                    let mut pin = None;
                    let mut apply = |op, chunk: &[[usize; 3]], pin| -> Result<(), ()> {
                        match op {
                            TapBatchOp::Copy {
                                source,
                                destination,
                            } => {
                                batch[destination..destination + source.len()]
                                    .copy_from_slice(&chunk[source]);
                            }
                            TapBatchOp::Ingest(positions) => {
                                match ring_plan(
                                    positions.start,
                                    base,
                                    physical_rows,
                                    256,
                                    positions.len(),
                                    pin,
                                ) {
                                    RingPlan::Fits => {}
                                    RingPlan::Compact { keep_from } => {
                                        base = keep_from;
                                        compactions += 1;
                                    }
                                    RingPlan::Grow {
                                        keep_from,
                                        phys_rows,
                                    } => {
                                        base = keep_from;
                                        physical_rows = phys_rows;
                                    }
                                }
                                ring.retain(|row: &[usize; 3]| row[0] >= base);
                                ring.extend_from_slice(&batch[..positions.len()]);
                                assert_eq!(ring, source[base - pos0..positions.end - pos0]);
                                emitted.push((positions.start, batch[..positions.len()].to_vec()));
                            }
                        }
                        Ok(())
                    };
                    let ends: Vec<_> = cut.into_iter().chain(std::iter::once(rows)).collect();
                    let mut at = 0;
                    for end in ends {
                        // First split a batch at a trunk edge, then at the capture
                        // boundary. Subsequent 4096-row chunks include folded tails.
                        while at < end {
                            let next = if at == 0 && end > 113 {
                                113
                            } else {
                                (at + 4096).min(end)
                            };
                            carry
                                .chunk(next - at, |op| apply(op, &source[at..next], pin))
                                .unwrap();
                            at = next;
                        }
                        if cut == Some(end) {
                            pin = Some((pos0 + end).saturating_sub(256).max(pos0));
                        }
                    }
                    carry.flush(|op| apply(op, &[], pin)).unwrap();
                    assert_eq!(emitted, expected, "rows={rows} pos0={pos0} cut={cut:?}");
                    assert_eq!(carry.next_position, pos0 + rows);
                    if rows > 8192 && cut.is_none() {
                        assert!(compactions > 0);
                    }
                }
            }
        }
    }

    /// The standalone entry point's bookkeeping (memra#365, day 20): every Copy reads only
    /// rows of the chunk the trunk just wrote, at most 255 rows survive a chunk edge (in the
    /// carry, never in a chunk sink), and the ingested batches are exactly the whole-buffer
    /// path's `(0..tp).chunks(256)` in order, so the drafter sees the same rows in the same
    /// batches at the same absolute positions.
    #[test]
    fn standalone_prime_consumes_each_chunk_before_the_next_and_keeps_the_256_row_partition() {
        fn grid(tp: usize) -> Vec<(usize, usize)> {
            // the single-device serial grid production builds (memra#1258: a sub-16 tail folds
            // into the last call only within the 4,096-row cap), on the default 32-row GDN grid
            crate::hybrid_forward::single_device_prime_ranges(tp, false, Some(32))
        }
        for tp in [
            16, 255, 256, 257, 4096, 4097, 4111, 4112, 8192, 8194, 16382, 32759, 65507,
        ] {
            let mut carry = TapBatchCarry::new(tp, 0);
            let mut ingested: Vec<std::ops::Range<usize>> = Vec::new();
            let mut written_rows = 0usize;
            for (start, end) in grid(tp) {
                let rows = end - start;
                let mut copied_from_this_chunk = 0usize;
                carry
                    .chunk(rows, |op| -> Result<(), ()> {
                        match op {
                            TapBatchOp::Copy { source, .. } => {
                                // never past the rows the trunk wrote for THIS chunk
                                assert!(
                                    source.end <= rows,
                                    "tp={tp} chunk {start}..{end} copy {source:?}"
                                );
                                copied_from_this_chunk += source.len();
                            }
                            TapBatchOp::Ingest(positions) => {
                                // only rows already copied can be ingested
                                assert!(positions.end <= start + copied_from_this_chunk);
                                ingested.push(positions);
                            }
                        }
                        Ok(())
                    })
                    .unwrap();
                written_rows += rows;
                // the whole chunk was consumed into the carry before the next chunk is primed;
                // what survives the edge is the carry's pending rows, under one batch
                assert_eq!(copied_from_this_chunk, rows, "tp={tp} chunk {start}..{end}");
                assert!(carry.pending < 256);
                let ingested_rows: usize = ingested.iter().map(|r| r.len()).sum();
                assert_eq!(ingested_rows + carry.pending, written_rows);
            }
            carry
                .flush(|op| -> Result<(), ()> {
                    match op {
                        TapBatchOp::Ingest(positions) => ingested.push(positions),
                        TapBatchOp::Copy { .. } => panic!("flush copies nothing"),
                    }
                    Ok(())
                })
                .unwrap();
            let expected: Vec<std::ops::Range<usize>> = (0..tp)
                .step_by(256)
                .map(|r0| r0..(r0 + 256).min(tp))
                .collect();
            assert_eq!(ingested, expected, "tp={tp}");
            assert_eq!(carry.next_position, tp);
            assert_eq!(carry.pending, 0);
        }
    }

    #[test]
    fn tap_hash_preserves_bits_across_arbitrary_capture_partitions() {
        let bits = [0, 0x8000_0000, 0x7fc0_0001, 0x7fc0_002a, 0x3f80_0000];
        let values: Vec<f32> = bits.iter().copied().map(f32::from_bits).collect();
        let bytes: Vec<u8> = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
        let expected = Sha256::digest(&bytes);
        for width in 1..=values.len() {
            let mut actual = Sha256::new();
            for part in values.chunks(width) {
                hash_f32_bits(&mut actual, part);
            }
            assert_eq!(actual.finalize(), expected);
        }
        let mut positive_zero = Sha256::new();
        let mut negative_zero = Sha256::new();
        hash_f32_bits(&mut positive_zero, &[0.0]);
        hash_f32_bits(&mut negative_zero, &[-0.0]);
        assert_ne!(positive_zero.finalize(), negative_zero.finalize());
    }
}

#[cfg(test)]
mod dspark_vt_tests {
    use super::{
        ConfidenceHead, DsparkVtPolicy, dspark_confidence_vt, dspark_slot_confidence_vt, ladder_vt,
    };

    /// Pre-sigmoid logit for a target probability: sigmoid(logit(p)) == p.
    fn logit(p: f32) -> f32 {
        (p / (1.0 - p)).ln()
    }

    #[test]
    fn confidence_vt_is_cumprod_survival_not_per_slot_threshold() {
        // sigmoids = [0.9, 0.8, 0.9, ...]: every PER-SLOT score clears tau=0.5, but
        // cumulative survival sinks below it at slot 6 (0.9, 0.72, 0.648, 0.583,
        // 0.525, then 0.472 < 0.5) — the window must stop where the EXPECTED
        // accepted-prefix stops paying, not where a slot looks locally fine.
        let raws: Vec<f32> = [0.9, 0.8, 0.9, 0.9, 0.9, 0.9, 0.9]
            .iter()
            .map(|&p| logit(p))
            .collect();
        assert_eq!(
            dspark_confidence_vt(&raws, 0.5, 8),
            6,
            "keeps 5 drafts + anchor"
        );
        // Tighter threshold closes the window sooner; looser opens it to the cap.
        assert_eq!(
            dspark_confidence_vt(&raws, 0.7, 8),
            3,
            "tau=0.7 keeps 2 drafts"
        );
        assert_eq!(
            dspark_confidence_vt(&raws, 0.05, 8),
            8,
            "tau→0 = full block"
        );
    }

    #[test]
    fn slot_arm_truncates_at_first_low_confidence_slot() {
        // Owner directive (2026-08-20): submit only the longest prefix whose EVERY
        // slot clears tau on its own sigmoid. On the survival test's raws
        // ([0.9, 0.8, 0.9 x5], tau=0.5) every slot clears per-slot, so the slot arm
        // opens the full block where survival stopped at 6 — the two stopping
        // statistics must stay distinct arms.
        let raws: Vec<f32> = [0.9, 0.8, 0.9, 0.9, 0.9, 0.9, 0.9]
            .iter()
            .map(|&p| logit(p))
            .collect();
        assert_eq!(dspark_slot_confidence_vt(&raws, 0.5, 8), 8);
        assert_eq!(dspark_confidence_vt(&raws, 0.5, 8), 6);
        // A low-confidence tail never enters verify: [0.9, 0.9, 0.3, 0.9, ...]
        // truncates at slot 3 REGARDLESS of the confident slots behind it — a kept
        // slot after a dropped one could never commit (prefix accept rule).
        let tail: Vec<f32> = [0.9, 0.9, 0.3, 0.9, 0.9, 0.9, 0.9]
            .iter()
            .map(|&p| logit(p))
            .collect();
        assert_eq!(
            dspark_slot_confidence_vt(&tail, 0.5, 8),
            3,
            "2 drafts + anchor"
        );
        // Tighter tau keeps less.
        assert_eq!(
            dspark_slot_confidence_vt(&tail, 0.95, 8),
            2,
            "floor at tau=0.95"
        );
    }

    #[test]
    fn confidence_vt_floor_and_cap() {
        // A hopeless round still verifies ONE draft (the draft forward is paid;
        // vt=1 would guarantee an empty round at the same cost class).
        let cold: Vec<f32> = [0.1f32, 0.1, 0.1].iter().map(|&p| logit(p)).collect();
        assert_eq!(
            dspark_confidence_vt(&cold, 0.5, 8),
            2,
            "floor = anchor + 1 draft"
        );
        assert_eq!(
            dspark_slot_confidence_vt(&cold, 0.5, 8),
            2,
            "slot arm same floor"
        );
        // The MEMRA_DFLASH_VERIFY_T cap still binds a confident round.
        let hot: Vec<f32> = vec![logit(0.99); 7];
        assert_eq!(dspark_confidence_vt(&hot, 0.5, 5), 5, "vt_cap binds");
        assert_eq!(
            dspark_confidence_vt(&hot, 0.5, 8),
            8,
            "full block when confident"
        );
        assert_eq!(
            dspark_slot_confidence_vt(&hot, 0.5, 5),
            5,
            "slot arm same cap"
        );
        // No scores (defensive): floor.
        assert_eq!(dspark_confidence_vt(&[], 0.5, 8), 2);
        assert_eq!(dspark_slot_confidence_vt(&[], 0.5, 8), 2);
    }

    #[test]
    fn ladder_vt_floor_never_exceeds_a_two_row_cap() {
        // accepted+1 inside [3, cap] at the usual caps.
        assert_eq!(ladder_vt(0, 8), 3, "floor");
        assert_eq!(ladder_vt(3, 8), 5, "one past the accepted run");
        assert_eq!(ladder_vt(7, 8), 8, "cap");
        assert_eq!(ladder_vt(0, 3), 3);
        // MEMRA_DFLASH_VERIFY_T=2 (FLAGS.md: clamp 2..block) or a one-draft block gives
        // vt_cap = 2; the ladder pins there instead of panicking in Ord::clamp.
        assert_eq!(ladder_vt(0, 2), 2);
        assert_eq!(ladder_vt(1, 2), 2);
    }

    #[test]
    fn vt_policy_env_seam_parses_and_refuses() {
        assert_eq!(
            DsparkVtPolicy::from_env_value(None, None, None),
            DsparkVtPolicy::Ladder,
            "default stays the shipped ladder — the H4 arm is opt-in"
        );
        assert_eq!(
            DsparkVtPolicy::from_env_value(Some(""), None, None),
            DsparkVtPolicy::Ladder
        );
        assert_eq!(
            DsparkVtPolicy::from_env_value(Some("ladder"), None, Some("0")),
            DsparkVtPolicy::Ladder,
            "ladder + ADAPT=0 = the fixed-window arm, untouched"
        );
        assert_eq!(
            DsparkVtPolicy::from_env_value(Some("confidence"), None, None),
            DsparkVtPolicy::Confidence { tau: 0.5 },
            "tau defaults to 0.5 (raw sigmoid, no STS sidecar — postmortem §3-H4)"
        );
        assert_eq!(
            DsparkVtPolicy::from_env_value(Some("confidence"), Some("0.35"), Some("1")),
            DsparkVtPolicy::Confidence { tau: 0.35 }
        );
        assert_eq!(
            DsparkVtPolicy::from_env_value(Some("confidence-slot"), Some("0.6"), None),
            DsparkVtPolicy::ConfidenceSlot { tau: 0.6 },
            "the owner-directive per-slot arm parses with the same tau env"
        );
        assert!(
            std::panic::catch_unwind(|| DsparkVtPolicy::from_env_value(
                Some("confidence-slot"),
                None,
                Some("0")
            ))
            .is_err(),
            "confidence-slot + MEMRA_DFLASH_ADAPT=0 must REFUSE like confidence"
        );
        assert!(
            std::panic::catch_unwind(|| DsparkVtPolicy::from_env_value(Some("static"), None, None))
                .is_err(),
            "unknown policy values must REFUSE, not default — a typo silently \
             reverting the window policy invalidates an A/B"
        );
        assert!(
            std::panic::catch_unwind(|| DsparkVtPolicy::from_env_value(
                Some("confidence"),
                None,
                Some("0")
            ))
            .is_err(),
            "confidence + MEMRA_DFLASH_ADAPT=0 is contradictory and must REFUSE"
        );
        for bad in ["0", "1", "1.5", "-0.1", "nan"] {
            assert!(
                std::panic::catch_unwind(|| DsparkVtPolicy::from_env_value(
                    Some("confidence"),
                    Some(bad),
                    None
                ))
                .is_err(),
                "tau={bad} must REFUSE (survival threshold lives in (0,1))"
            );
        }
    }

    #[test]
    fn raw_score_matches_the_parity_gate_dot() {
        // The head is a raw linear proj over [hidden ; markov_prev_embedding] + b —
        // the exact stage-5 contract in dspark_q38_parity.rs.
        let ch = ConfidenceHead {
            w: vec![0.5, -1.0, 2.0, 0.25, -0.5],
            b: 0.125,
            in_dim: 5,
            with_markov: true,
        };
        let hidden = [1.0f32, 2.0, 3.0];
        let emb = [4.0f32, 8.0];
        let want = 0.125 + 0.5 * 1.0 - 1.0 * 2.0 + 2.0 * 3.0 + 0.25 * 4.0 - 0.5 * 8.0;
        assert_eq!(ch.raw_score(&hidden, Some(&emb)), want);
        let ch_plain = ConfidenceHead {
            w: vec![0.5, -1.0, 2.0],
            b: -0.25,
            in_dim: 3,
            with_markov: false,
        };
        let want_plain = -0.25 + 0.5 * 1.0 - 1.0 * 2.0 + 2.0 * 3.0;
        assert_eq!(ch_plain.raw_score(&hidden, None), want_plain);
    }
}

#[cfg(test)]
mod dflash_kv_ring_tests {
    use super::{RingPlan, ring_plan};

    // q38-dflash2 geometry: window 2048 + block 16 = 2064 rows; ring buffer 2*2064 + 16 = 4144.
    const W: usize = 2064;
    const P: usize = 4144;

    #[test]
    fn fits_until_the_physical_buffer_is_full() {
        assert_eq!(ring_plan(0, 0, P, W, 16, None), RingPlan::Fits);
        assert_eq!(ring_plan(P - 16, 0, P, W, 16, None), RingPlan::Fits);
        assert_ne!(ring_plan(P - 15, 0, P, W, 16, None), RingPlan::Fits);
    }

    #[test]
    fn compaction_keeps_exactly_the_trailing_window() {
        // 4130 rows resident from base 0, a block arrives: keep [4130-2064, 4130).
        assert_eq!(
            ring_plan(4130, 0, P, W, 16, None),
            RingPlan::Compact {
                keep_from: 4130 - W
            }
        );
        // After that compaction the next one is a full window away.
        let base = 4130 - W;
        assert_eq!(ring_plan(4130 + 16, base, P, W, 16, None), RingPlan::Fits);
        assert_eq!(
            ring_plan(base + P - 16, base, P, W, 16, None),
            RingPlan::Fits
        );
    }

    #[test]
    fn a_pinned_capture_extends_what_is_kept() {
        // Capture at 3000 pinned to keep [3000-2064=936, ..): compaction at len 4130 keeps
        // from 936, which fits (4130-936+16 = 3210 <= 4144).
        assert_eq!(
            ring_plan(4130, 0, P, W, 16, Some(936)),
            RingPlan::Compact { keep_from: 936 }
        );
        // A pin far behind still fits after compaction (4130-10+16 = 4136 <= 4144): compact.
        assert_eq!(
            ring_plan(4130, 0, P, W, 16, Some(10)),
            RingPlan::Compact { keep_from: 10 }
        );
        // A pin at the very first row leaves nothing to drop: grow instead of losing rows.
        assert_eq!(
            ring_plan(4130, 0, P, W, 16, Some(0)),
            RingPlan::Grow {
                keep_from: 0,
                phys_rows: 4130 + 16 + W
            }
        );
    }

    #[test]
    fn keep_from_never_drops_below_base() {
        // base already at 3000: a pin at 10 cannot resurrect rows; keep from base and grow.
        assert_eq!(
            ring_plan(3000 + P - 8, 3000, P, W, 16, Some(10)),
            RingPlan::Grow {
                keep_from: 3000,
                phys_rows: (P - 8) + 16 + W
            }
        );
    }

    #[test]
    fn resident_bytes_are_constant_under_the_ring_and_linear_without_it() {
        // The q38 geometry: 8 kv-heads x 128 x f32 x K+V x 5 layers = 40,960 B per row.
        let cfg = super::DflashCfg {
            hidden: 5376,
            n_head: 64,
            n_kv: 8,
            head_dim: 128,
            n_ff: 10752,
            n_layer: 5,
            eps: 1e-6,
            rope_theta: 1e6,
            block_size: 16,
            mask_token_id: 4,
            target_layer_ids: vec![1, 12, 23, 35, 46, 57],
            sliding_window: 2048,
            layer_sliding: vec![true, true, true, true, false],
            strategy_dspark: false,
            is_causal: None,
        };
        let row = 8 * 128 * 4 * 2 * 5;
        assert_eq!(row, 40_960);
        // Ring: 2 x (2048 + 16) + 16 = 4,144 rows for any cap above it.
        assert_eq!(
            super::dflash_kv_resident_bytes(&cfg, 30_000, true),
            4_144 * row
        );
        assert_eq!(
            super::dflash_kv_resident_bytes(&cfg, 262_144, true),
            4_144 * row
        );
        // A short cap stays below the ring size (cap + block).
        assert_eq!(
            super::dflash_kv_resident_bytes(&cfg, 1_000, true),
            1_016 * row
        );
        // Door off: the whole cap plus a block, the pre-lane allocation.
        assert_eq!(
            super::dflash_kv_resident_bytes(&cfg, 30_000, false),
            30_016 * row
        );
    }

    #[test]
    fn door_off_geometry_never_compacts() {
        // Door off: phys_rows == cap + block, and ingest refuses past cap first, so any
        // add that fits the cap fits the buffer.
        let cap = 65_536;
        for len in [0usize, 1, W, 10_000, cap - 16] {
            assert_eq!(ring_plan(len, 0, cap + 16, W, 16, None), RingPlan::Fits);
        }
    }

    /// memra#1159: the window accessor saturates. A drafter with no sliding layer reads every
    /// row (`usize::MAX`); a finite window is `sliding_window + block`.
    #[test]
    fn window_rows_saturates_for_a_drafter_with_no_sliding_layer() {
        use super::dflash_windowless_ring_tests::windowless_dspark_cfg;
        assert_eq!(windowless_dspark_cfg().window_rows(), usize::MAX);
        let finite = super::DflashCfg {
            sliding_window: 2048,
            block_size: 16,
            ..windowless_dspark_cfg()
        };
        assert_eq!(finite.window_rows(), W);
    }

    /// memra#1159: what a windowless grow really does. Its KV is sized `cap + block` and never
    /// plans one; a KV that did would plan `usize::MAX` rows, and the plane-size check
    /// `ensure_room` runs before any allocation refuses it by name. Finite grows pass the check.
    #[test]
    fn a_windowless_grow_is_refused_by_the_plane_size_check() {
        let row_words = 8 * 128;
        let RingPlan::Grow { phys_rows, .. } = ring_plan(0, 0, 5, usize::MAX, 16, None) else {
            panic!("a 16-row write into 5 rows with nothing to compact must grow");
        };
        assert_eq!(phys_rows, usize::MAX);
        let err = super::dflash_kv_plane_words(phys_rows, row_words).unwrap_err();
        assert!(err.contains("overflows"), "{err}");
        for (len, base, pin) in [(4130usize, 0usize, Some(0)), (3000 + P - 8, 3000, Some(10))] {
            let RingPlan::Grow {
                keep_from,
                phys_rows,
            } = ring_plan(len, base, P, W, 16, pin)
            else {
                panic!("len {len} base {base}: expected a grow");
            };
            assert!(phys_rows >= len - keep_from + 16);
            assert_eq!(
                super::dflash_kv_plane_words(phys_rows, row_words),
                Ok(phys_rows * row_words)
            );
        }
    }

    /// memra#1093: the soft keep a parked session's rewind needs never allocates. It extends a
    /// compaction like a pin while the kept rows fit the buffer, and is dropped (the plan without
    /// it runs) the moment keeping it would grow the ring.
    #[test]
    fn the_rewind_keep_extends_a_compaction_but_never_grows_the_ring() {
        use super::ring_keep_plan;
        // A boundary at 2,944 keeps [880, ..): at len 4,130 that fits (4,130-880+16 <= 4,144).
        assert_eq!(
            ring_keep_plan(4130, 0, P, W, 16, None, Some(880)),
            (RingPlan::Compact { keep_from: 880 }, true)
        );
        // No compaction due: the keep survives untouched.
        assert_eq!(
            ring_keep_plan(3000, 0, P, W, 16, None, Some(880)),
            (RingPlan::Fits, true)
        );
        // Decode ran on until the kept rows no longer fit: dropped, the plain compaction runs.
        assert_eq!(
            ring_keep_plan(5100, 880, P, W, 16, None, Some(880)),
            (
                RingPlan::Compact {
                    keep_from: 5100 - W
                },
                false
            )
        );
        // A keep the ring already compacted past is lost.
        assert_eq!(
            ring_keep_plan(4130, 1000, P, W, 16, None, Some(880)),
            (ring_plan(4130, 1000, P, W, 16, None), false)
        );
        // A hard pin keeps its own plan, growth included: a keep at the pin costs nothing more
        // and survives, a keep below it that would grow the ring is dropped.
        assert_eq!(
            ring_keep_plan(4130, 0, P, W, 16, Some(0), Some(0)),
            (ring_plan(4130, 0, P, W, 16, Some(0)), true)
        );
        assert_eq!(
            ring_keep_plan(4130, 0, P, W, 16, Some(20), Some(0)),
            (RingPlan::Compact { keep_from: 20 }, false)
        );
    }

    /// memra#1093: a drafter rewinds to `pos` only when it still holds every row a cold prime of
    /// the first `pos` tokens would let a later round read.
    #[test]
    fn a_drafter_rewinds_only_with_the_whole_window_below_the_point() {
        use super::dkv_rewind_refusal;
        assert_eq!(dkv_rewind_refusal(2944, 3200, 880, 0, W), None);
        assert_eq!(dkv_rewind_refusal(2944, 3200, 0, 0, W), None);
        // Short streams: the window reaches row 0.
        assert_eq!(dkv_rewind_refusal(1024, 1500, 0, 0, W), None);
        assert!(
            dkv_rewind_refusal(2944, 2900, 0, 0, W).is_some(),
            "past the length"
        );
        assert!(
            dkv_rewind_refusal(2944, 3200, 881, 0, W).is_some(),
            "compacted away"
        );
        assert!(
            dkv_rewind_refusal(2944, 3200, 0, 881, W).is_some(),
            "a cold-drafter floor"
        );
        assert!(
            dkv_rewind_refusal(1024, 1500, 0, 1, W).is_some(),
            "a floor above row 0"
        );
    }
}

#[cfg(test)]
mod dspark_prefix_capture_tests {
    use super::{dspark_spec_prompt_fits, take_dspark_prefix_capture};

    /// INCIDENT REGRESSION (2026-08-25). This gate is the only admission check the dspark
    /// route has, and it checked the ctx ceiling ONLY — so a short prompt was admitted and
    /// then panicked in the cold prime (`prime_cache needs T >= 16`), inside the GPU worker
    /// thread, which exits 70 and kills every live session on the box. Two crash loops and
    /// ~5 minutes of customer 502s came from a 5-token "Say OK." — the class our own
    /// watchdog sends. The floor belongs HERE, in the gate, not in each caller.
    #[test]
    fn a_prompt_below_the_prime_floor_never_enters_the_dspark_route() {
        let floor = crate::hybrid_forward::PRIME_MIN_T;
        for short in [1usize, 5, floor - 1] {
            assert!(
                !dspark_spec_prompt_fits(short, 262_144, 8, 2_048, true),
                "a {short}-token prompt must decline to the plain path, not prime"
            );
        }
        // At and above the floor the route admits exactly as before (ceiling still applies).
        assert!(dspark_spec_prompt_fits(floor, 262_144, 8, 2_048, true));
        assert!(dspark_spec_prompt_fits(512, 262_144, 8, 2_048, true));
        assert!(!dspark_spec_prompt_fits(512, 300, 8, 2_048, true));
    }

    #[test]
    fn session_prompt_preflight_matches_dflash2_and_windowed_caps() {
        // DFlash2 uses the request ctx cap: prompt + block + 8 fits exactly, one row less does not.
        assert!(dspark_spec_prompt_fits(96, 111, 7, 2_048, true));
        assert!(!dspark_spec_prompt_fits(96, 110, 7, 2_048, true));

        // Legacy/windowed drafts are additionally bounded by their own sliding window.
        assert!(dspark_spec_prompt_fits(113, 8_192, 7, 128, false));
        assert!(!dspark_spec_prompt_fits(114, 8_192, 7, 128, false));
        assert!(!dspark_spec_prompt_fits(
            usize::MAX,
            usize::MAX,
            7,
            usize::MAX,
            true,
        ));
    }

    #[test]
    fn prompt_end_capture_is_full_prompt_and_one_shot() {
        let prompt_len = 96;
        let mut slot = Some(crate::spec::SpecBoundaryCapture {
            snap: crate::cache::CacheSnapshot {
                kv_len: Vec::new(),
                tp_kv_len: Vec::new(),
                conv: Vec::new(),
                ssm: Vec::new(),
                pos: prompt_len,
            },
            pos: prompt_len,
            logits: vec![1.0, 2.0],
            last_h: Vec::new(),
            latent_tails: Vec::new(),
        });

        let capture = take_dspark_prefix_capture(&mut slot).expect("first drain gets capture");
        assert_eq!(capture.pos, prompt_len, "capture is at full prompt end");
        assert_eq!(capture.snap.pos, prompt_len);
        assert!(
            capture.last_h.is_empty(),
            "DFlash publishes no hidden anchor"
        );
        assert!(
            take_dspark_prefix_capture(&mut slot).is_none(),
            "capture drains exactly once",
        );
    }
}

#[cfg(test)]
mod dflash_precision_tests {
    use super::dflash_precision;

    #[test]
    fn default_and_supported_precision_programs_are_explicit() {
        assert_eq!(dflash_precision(None), Ok("q4"));
        for prec in ["q4", "q8", "mixed", "bf16", "fc"] {
            assert_eq!(dflash_precision(Some(prec)), Ok(prec));
        }
    }

    #[test]
    fn q5_and_typos_refuse_instead_of_silently_selecting_q8() {
        for prec in ["q5", "Q4", "", "typo"] {
            let err = dflash_precision(Some(prec)).unwrap_err();
            assert!(err.contains("want q4, q8, mixed, bf16, or fc"));
        }
    }
}

#[cfg(test)]
mod dflash_tensor_contract_tests {
    use super::{
        validate_dflash_attention_geometry, validate_dflash_tensor, validate_layer_layout,
        validate_selector_top_k,
    };
    use memra_gguf::safetensors::StInfo;

    #[test]
    fn named_tensor_contract_refuses_wrong_dtype_rank_and_shape_before_cuda() {
        let valid = StInfo {
            dtype: "BF16".into(),
            shape: vec![8, 4],
            data_offsets: [0, 64],
        };
        assert!(validate_dflash_tensor("w", &valid, &[4, 8]).is_ok());

        let mut bad = valid.clone();
        bad.dtype = "F32".into();
        assert!(
            validate_dflash_tensor("w", &bad, &[4, 8])
                .unwrap_err()
                .contains("dtype")
        );
        bad = valid.clone();
        bad.shape = vec![32];
        assert!(
            validate_dflash_tensor("w", &bad, &[4, 8])
                .unwrap_err()
                .contains("shape")
        );
        assert!(
            validate_dflash_tensor("w", &valid, &[8, 4])
                .unwrap_err()
                .contains("expected")
        );
    }

    #[test]
    fn attention_and_selector_geometry_refuse_before_cuda() {
        assert!(validate_dflash_attention_geometry(64, 8, 128).is_ok());
        assert!(validate_dflash_attention_geometry(63, 8, 128).is_err());
        assert!(validate_dflash_attention_geometry(64, 0, 128).is_err());
        assert!(validate_dflash_attention_geometry(usize::MAX, 1, 2).is_err());
        assert!(validate_selector_top_k(16, 128).is_ok());
        assert!(validate_selector_top_k(0, 128).is_err());
        assert!(validate_selector_top_k(129, 128).is_err());
        assert!(validate_layer_layout(&[true, true], 2).is_ok());
        assert!(validate_layer_layout(&[true], 2).is_err());
    }
}

#[cfg(test)]
mod dspark_boundary_capture_tests {
    use super::{DsparkCapture, dspark_boundary_split};

    const GRID: usize = 32;

    fn split(at: Option<usize>, cap: bool, tp: usize) -> Result<Option<usize>, String> {
        let c = match (cap, at) {
            (false, _) => DsparkCapture::Off,
            (true, None) => DsparkCapture::PromptEnd,
            (true, Some(b)) => DsparkCapture::Boundary(b),
        };
        dspark_boundary_split(c, tp, GRID).map_err(|e| e.to_string())
    }

    #[test]
    fn no_boundary_keeps_the_monolithic_prime() {
        // The shipped path: capture requested, no boundary -> one prime, capture at prompt end.
        assert_eq!(split(None, true, 1024), Ok(None));
        // A boundary with capture OFF must never split: that is the prefix-cache-disabled
        // byte path and it stays exactly one prime_cache call.
        assert_eq!(split(Some(512), false, 1024), Ok(None));
    }

    #[test]
    fn on_grid_boundary_inside_the_prompt_splits() {
        assert_eq!(split(Some(512), true, 1024), Ok(Some(512)));
        assert_eq!(split(Some(GRID), true, 1024), Ok(Some(GRID)));
        assert_eq!(split(Some(1024 - GRID), true, 1024), Ok(Some(1024 - GRID)));
    }

    #[test]
    fn degenerate_boundaries_fall_back_instead_of_failing() {
        // 0 and >= tp are not splits of this prompt at all — the caller gets the prompt-end
        // capture rather than an error, because neither is a numerical hazard.
        assert_eq!(split(Some(0), true, 1024), Ok(None));
        assert_eq!(split(Some(1024), true, 1024), Ok(None));
        assert_eq!(split(Some(2048), true, 1024), Ok(None));
    }

    #[test]
    fn off_grid_boundary_is_refused_not_honoured() {
        // THE RED ARM. An off-grid split silently changes the WY fold grid and diverges from
        // row L on (LONGCTX-EXACTNESS-20260821). It must fail loudly, never serve.
        for b in [1usize, 31, 513, 607, 1000] {
            let got = split(Some(b), true, 2048);
            assert!(
                got.is_err(),
                "off-grid boundary {b} must be refused, got {got:?}"
            );
            let msg = got.unwrap_err();
            assert!(
                msg.contains("off the prime grid"),
                "refusal must name the grid: {msg}"
            );
        }
        // A zero grid is a broken engine constant, not a licence to split.
        assert!(dspark_boundary_split(DsparkCapture::Boundary(512), 1024, 0).is_err());
    }

    #[test]
    fn dspark_resume_split_captures_only_a_grid_boundary_strictly_inside_the_suffix() {
        use crate::hybrid_forward::PRIME_MIN_T;
        let grid = 64;
        // restored trunk of 13,440 rows, a 2,048-token suffix, new-prompt boundary at 14,592
        assert_eq!(
            super::dspark_resume_split(DsparkCapture::Boundary(14_592), 13_440, 2_048, grid)
                .unwrap(),
            Some(1_152)
        );
        // PromptEnd and Off never capture on resume
        assert_eq!(
            super::dspark_resume_split(DsparkCapture::PromptEnd, 13_440, 2_048, grid).unwrap(),
            None
        );
        assert_eq!(
            super::dspark_resume_split(DsparkCapture::Off, 13_440, 2_048, grid).unwrap(),
            None
        );
        // at or before the restored trunk: the entry restored from already covers it
        assert_eq!(
            super::dspark_resume_split(DsparkCapture::Boundary(13_440), 13_440, 2_048, grid)
                .unwrap(),
            None
        );
        assert_eq!(
            super::dspark_resume_split(DsparkCapture::Boundary(13_376), 13_440, 2_048, grid)
                .unwrap(),
            None
        );
        // at the suffix end: that is the header cut, the #248 bug
        assert_eq!(
            super::dspark_resume_split(DsparkCapture::Boundary(15_488), 13_440, 2_048, grid)
                .unwrap(),
            None
        );
        // a half shorter than PRIME_MIN_T leaves draft taps unfilled: skip, do not split
        assert_eq!(
            super::dspark_resume_split(
                DsparkCapture::Boundary(13_440 + PRIME_MIN_T - 1),
                13_440,
                2_048,
                grid
            )
            .unwrap(),
            None
        );
        assert_eq!(
            super::dspark_resume_split(
                DsparkCapture::Boundary(15_488 - (PRIME_MIN_T - 1)),
                13_440,
                2_048,
                grid
            )
            .unwrap(),
            None
        );
        // off-grid inside the suffix is an ERROR, never a silent unsplit prime
        assert!(
            super::dspark_resume_split(DsparkCapture::Boundary(14_600), 13_440, 2_048, grid)
                .is_err()
        );
        assert!(
            super::dspark_resume_split(DsparkCapture::Boundary(14_592), 13_440, 2_048, 0).is_err()
        );
    }
}

/// memra#1159: the KV ring of a drafter with no sliding layer (`sliding_window = usize::MAX`).
/// Only APIs main already had, so this module also runs against main's code (the fail-before
/// receipt in research/dspark-ingest-ring-20261110/).
#[cfg(test)]
pub(crate) mod dflash_windowless_ring_tests {
    use super::{RingPlan, dflash_kv_phys_rows, dflash_kv_resident_bytes, ring_plan};

    /// The q38 DSpark agentic export's geometry: five full-attention layers, block 7, and
    /// `sliding_window: null` in its config, which the loader reads as `usize::MAX`.
    pub(crate) fn windowless_dspark_cfg() -> super::DflashCfg {
        super::DflashCfg {
            hidden: 5120,
            n_head: 40,
            n_kv: 8,
            head_dim: 128,
            n_ff: 10240,
            n_layer: 5,
            eps: 1e-6,
            rope_theta: 1e7,
            block_size: 7,
            mask_token_id: 248_077,
            target_layer_ids: vec![4, 16, 28, 40, 52],
            sliding_window: usize::MAX,
            layer_sliding: vec![false; 5],
            strategy_dspark: true,
            is_causal: None,
        }
    }

    /// memra#1159: a drafter with no sliding layer has `window_rows == usize::MAX`. Its
    /// attention reads every row, so its ring is the door-off geometry (`cap + block` rows) and
    /// every prime ingest, round block and kept-row ingest fits without a compaction or a grow.
    /// `2 * window_rows + block` used to wrap to 5 rows. The gate's first prime ingest
    /// (16 rows) then planned a grow to `0 + 16 + usize::MAX`, which wrapped to 15 rows, and
    /// copying 16 rows into 15 panicked.
    #[test]
    fn a_windowless_drafter_ring_holds_every_row_and_never_grows() {
        let cfg = windowless_dspark_cfg();
        let b = cfg.block_size;
        let window_rows = cfg.sliding_window.saturating_add(b);
        assert_eq!(window_rows, usize::MAX);
        // The gate's cap (prompt 16, ngen 96: prompt + ngen + block + 8) and a served cap.
        for (prompt, cap) in [(16usize, 16 + 96 + b + 8), (300, 262_144)] {
            let phys_rows = dflash_kv_phys_rows(&cfg, cap, true);
            assert_eq!(phys_rows, cap + b, "cap {cap}");
            let plan =
                |len: usize, add: usize| ring_plan(len, 0, phys_rows, window_rows, add, None);
            let mut len = 0;
            // The prime's 256-row tap batches (`TapBatchCarry`).
            while len < prompt {
                let rows = (prompt - len).min(256);
                assert_eq!(
                    plan(len, rows),
                    RingPlan::Fits,
                    "prime ingest at {len}, cap {cap}"
                );
                len += rows;
            }
            // Rounds: the block lands transiently at `len`, then up to `b + 1` kept rows ingest.
            while len < cap {
                assert_eq!(
                    plan(len, b),
                    RingPlan::Fits,
                    "round block at {len}, cap {cap}"
                );
                let keep = (b + 1).min(cap - len);
                assert_eq!(
                    plan(len, keep),
                    RingPlan::Fits,
                    "ingest at {len}, cap {cap}"
                );
                len += keep;
            }
        }
    }

    /// A window whose double overflows while its sum does not (between `usize::MAX / 2` and
    /// `usize::MAX`) gets the door-off ring too. The plain `2 * w + b` wrapped it to 21 rows.
    #[test]
    fn a_window_whose_double_overflows_still_gets_the_door_off_ring() {
        let cfg = super::DflashCfg {
            sliding_window: usize::MAX / 2 + 1,
            ..windowless_dspark_cfg()
        };
        let sum = cfg.sliding_window.checked_add(cfg.block_size);
        assert!(sum.is_some_and(|w| w.checked_mul(2).is_none()));
        for cap in [127usize, 8192, 262_144] {
            assert_eq!(dflash_kv_phys_rows(&cfg, cap, true), cap + cfg.block_size);
        }
    }

    /// Admission charges a windowless session its whole `cap + block` ring, 40,960 B per row at
    /// this geometry. Main charged 5 rows (204,800 B) whatever the cap.
    #[test]
    fn a_windowless_session_is_charged_its_whole_cap() {
        let cfg = windowless_dspark_cfg();
        let row = 8 * 128 * 4 * 2 * 5;
        assert_eq!(row, 40_960);
        for cap in [8192usize, 30_000] {
            assert_eq!(dflash_kv_resident_bytes(&cfg, cap, true), (cap + 7) * row);
        }
    }

    /// A windowless grow never plans fewer rows than its write: the slack saturates to
    /// `usize::MAX`. Main's plain sum planned 15 rows for a 16-row write and 47 for 48.
    #[test]
    fn a_windowless_grow_never_plans_fewer_rows_than_its_write() {
        let grow = |len, phys_rows, add| ring_plan(len, 0, phys_rows, usize::MAX, add, None);
        let max = RingPlan::Grow {
            keep_from: 0,
            phys_rows: usize::MAX,
        };
        assert_eq!(grow(0, 5, 16), max);
        assert_eq!(grow(40, 47, 8), max);
    }
}
