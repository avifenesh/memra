//! Pure-CPU DSpark / DFlash / DFlash2 policy, candidate-selector walks, and
//! acceptance math.
//!
//! Every item in this module is CUDA-free so both the serving runtime
//! (`memra-engine`) and standalone CPU verification harnesses share one
//! implementation.

/// Exact widening of packed little-endian BF16 bytes into F32 values.
fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        .collect()
}

/// One bf16 codebook row -> f32 (exact widening).
fn cb_row(cb: &[u8], tok: usize, rank: usize) -> Vec<f32> {
    bf16_to_f32(&cb[tok * rank * 2..(tok + 1) * rank * 2])
}

/// The per-row top-k selector's exhausted-slot sentinel. `topk_rows_f32` and its
/// sharded twin fill a slot they could not fill with `0xffffffff`: a row with
/// fewer than `k` finite values (in practice an all-NaN logits row, since every
/// comparison against NaN is false and a NaN therefore never enters a candidate
/// list).
pub const TOPK_EMPTY_SLOT: u32 = u32::MAX;

/// Refuse a candidate buffer the selector could not fill.
///
/// A sentinel row reaching the walk means the draft logits were not a number.
/// Clamping would silently draft a wrong token; panicking inside the walk kills
/// the worker thread. Returning `Err` fails a single request instead.
///
/// `bound` is the selector's own column space (`n_vocab` handed to `topk_rows`:
/// trim rank count on a trimmed FR-Spec head, or target vocabulary on a full
/// head). Checked before any d2t remap so a sentinel cannot index out of bounds.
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
/// slot `p`, `score(k) = unary[p,k] + <pred_codebook[prev] .* hidden_proj_row[p],
/// succ_codebook[cand[p,k]]>`, argmax over the top-k candidate set; the chosen
/// candidate seeds the next slot sequentially. Ties break to the lowest `k`
/// (torch argmax convention).
///
/// `unary`/`cand`: `[nd, top_k]` row-major; `hproj`: `[nd, rank]` row-major.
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

/// [`dflash2_walk_greedy`] with the per-slot confidence recorded: `q[p]` is the
/// T=1 softmax over the slot's candidate-set scores of the chosen candidate (the
/// greedy twin of [`dflash2_walk_sampled`]'s recorded `q_chosen`). Argmax
/// selection is unchanged.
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
        // matching the sampled walk's numeric discipline), of the argmaxed candidate.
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

/// Harvest convention for DFlash/DSpark block-diffusion drafters.
///
/// The DFlash and DSpark SpecForge training strategies supervise different rows
/// of the same `[anchor, MASK x b-1]` block, so the row -> trunk-position
/// mapping is a property of the checkpoint's training strategy:
///
/// - **Dflash** (mask-fill; `OnlineDFlashModel`): row `k` is trained to predict
///   the token at position `anchor + k`; the anchor row is untrained. Drafts are
///   rows `1..b-1`.
/// - **Dspark** (shifted; `OnlineDSparkModel`, `training.strategy: dspark`): row
///   `k` is trained to predict the token at `anchor + k + 1`, with all rows
///   supervised including the anchor row. Drafts are rows `0..b-1`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DsparkHarvest {
    /// Mask-fill: drafts = rows `1..b-1`, row `k` fills position `anchor + k`.
    Dflash,
    /// Shifted: drafts = rows `0..b-1`, row `k` predicts position `anchor + k + 1`.
    Dspark,
}

impl DsparkHarvest {
    /// Resolve the non-DFlash2 harvest convention: explicit
    /// `MEMRA_DSPARK_HARVEST={dflash|dspark}` wins (unknown values refuse loudly);
    /// unset defers to the checkpoint's own training-strategy census.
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

    /// Env-only parser (no checkpoint census): unset = `Dflash`, the historical arm.
    /// Kept for the explicit-value path of [`Self::resolve_value`] and seam tests.
    pub fn from_env_value(v: Option<&str>) -> Self {
        match v {
            None | Some("") | Some("dflash") => DsparkHarvest::Dflash,
            Some("dspark") => DsparkHarvest::Dspark,
            Some(other) => panic!(
                "MEMRA_DSPARK_HARVEST={other}: unknown harvest convention (dflash|dspark); \
                 refusing: a wrong convention verifies every draft slot against a position \
                 the drafter row was not trained for (DSPARK-POSTMORTEM-20260820.md)"
            ),
        }
    }

    /// Resolve the harvest convention from the process environment for a loaded
    /// drafter described by `(is_dflash2, strategy_dspark)`.
    pub fn for_family(is_dflash2: bool, strategy_dspark: bool) -> Self {
        Self::for_family_value(
            is_dflash2,
            std::env::var("MEMRA_DSPARK_HARVEST").ok().as_deref(),
            strategy_dspark,
        )
    }

    /// Family-keyed first, then strategy-keyed resolution:
    /// - DFlash2 is mask-fill by construction (`b - 1` drafts); an env value
    ///   contradicting the census (`dspark`) refuses loudly.
    /// - Every other checkpoint rides [`Self::resolve_value`].
    pub fn for_family_value(is_dflash2: bool, env: Option<&str>, strategy_dspark: bool) -> Self {
        if is_dflash2 {
            if env == Some("dspark") {
                panic!(
                    "MEMRA_DSPARK_HARVEST=dspark with a DFlash2 checkpoint: DFlash2 \
                     is mask-fill (b-1 drafts, anchor row is not a draft; reference \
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

    /// First drafter output row consumed as a draft candidate.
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

    /// The position offset (relative to the round anchor at the block's row 0)
    /// that drafter output row `row` is trained to predict under this convention.
    pub fn trained_offset_of_row(self, row: usize) -> usize {
        match self {
            DsparkHarvest::Dflash => row,
            DsparkHarvest::Dspark => row + 1,
        }
    }
}

/// Checkpoint training-strategy census over raw `config.json` text (minimal
/// extractor without a JSON crate dependency). True iff the export declares
/// the DSpark strategy: `architectures` naming a `DSpark` model class or
/// `dflash_config.projector_type == "dspark"`.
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

/// Accepted-prefix length of a round's candidates against the trunk's verify
/// argmaxes: `cand[0]` is the round anchor (already decided), `cand[1..]` are
/// the drafts, and `vam[j]` is the trunk's argmax prediction for position
/// `anchor + j + 1`. Returns `m`, the number of accepted drafts (`cand[1..=m]`
/// committed, `vam[m]` becomes the next anchor).
pub fn dspark_accept_prefix(cand: &[u32], vam: &[u32], vt: usize) -> usize {
    let mut m = 0usize;
    while m < vt - 1 && cand[m + 1] == vam[m] {
        m += 1;
    }
    m
}

/// Verify-window policy for the DSpark/DFlash round.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum DsparkVtPolicy {
    /// Reactive ladder: `vt = ladder_vt(m, vt_cap)` per round
    /// (`MEMRA_DFLASH_ADAPT=0` pins `vt` at `vt_cap`).
    Ladder,
    /// `MEMRA_DSPARK_VT=confidence`: per-round window from cumulative survival
    /// (`prod p_j >= tau`) of the accept-rate head's sigmoid scores (default
    /// `tau = 0.5`) or DFlash2's pre-sample selector top-1 probabilities
    /// (default `tau = 0.25`).
    Confidence { tau: f32 },
    /// `MEMRA_DSPARK_VT=confidence-slot`: submit the longest draft prefix whose
    /// every slot clears `tau` (default `0.5`) on the accept-rate head's sigmoid
    /// or DFlash2's pre-sample selector top-1 probability.
    ConfidenceSlot { tau: f32 },
}

impl DsparkVtPolicy {
    /// Default cumulative survival threshold for DFlash2 selector-confidence
    /// verify window sizing (`MEMRA_DSPARK_VT` unset or `confidence` without
    /// `MEMRA_DSPARK_VT_TAU`).
    pub const DFLASH2_DEFAULT_TAU: f32 = 0.25;

    /// Served resolution for a checkpoint with an optional external accept-rate
    /// head (preserves the original single-bool signature).
    pub fn resolve(has_confidence_head: bool) -> Self {
        Self::resolve_for_draft(has_confidence_head, false)
    }

    /// Served resolution for any DSpark/DFlash checkpoint under a caller-supplied
    /// DFlash2 verify-window default:
    /// - Explicit `MEMRA_DSPARK_VT={ladder|confidence|confidence-slot}` always wins
    ///   (unknown values refuse loudly).
    /// - Unset with an external accept-rate head resolves to `ConfidenceSlot { tau: 0.5 }`.
    /// - Unset on a head-less DFlash2 checkpoint resolves to `Confidence { tau }` when
    ///   `dflash2_default_tau` is `Some(tau)`, or `Ladder` when `None`.
    /// - Unset on a checkpoint with neither signal resolves to `Ladder`.
    pub fn resolve_for_dflash2_default(
        has_confidence_head: bool,
        has_dflash2: bool,
        dflash2_default_tau: Option<f32>,
    ) -> Self {
        Self::resolve_for_dflash2_default_value(
            std::env::var("MEMRA_DSPARK_VT").ok().as_deref(),
            std::env::var("MEMRA_DSPARK_VT_TAU").ok().as_deref(),
            std::env::var("MEMRA_DFLASH_ADAPT").ok().as_deref(),
            has_confidence_head,
            has_dflash2,
            dflash2_default_tau,
        )
    }

    /// Served resolution for any DSpark/DFlash checkpoint (using the default
    /// `DFLASH2_DEFAULT_TAU = 0.25` selector-confidence threshold for head-less DFlash2):
    /// - Explicit `MEMRA_DSPARK_VT={ladder|confidence|confidence-slot}` always wins
    ///   (unknown values refuse loudly).
    /// - Unset with an external accept-rate head resolves to `ConfidenceSlot { tau: 0.5 }`.
    /// - Unset on a head-less DFlash2 checkpoint resolves to `Confidence { tau: 0.25 }`.
    /// - Unset on a checkpoint with neither signal resolves to `Ladder`.
    pub fn resolve_for_draft(has_confidence_head: bool, has_dflash2: bool) -> Self {
        Self::resolve_for_dflash2_default(
            has_confidence_head,
            has_dflash2,
            Some(Self::DFLASH2_DEFAULT_TAU),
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
        Self::resolve_for_dflash2_default_value(
            vt,
            tau,
            adapt,
            has_confidence_head,
            has_dflash2,
            Some(Self::DFLASH2_DEFAULT_TAU),
        )
    }

    pub fn resolve_for_dflash2_default_value(
        vt: Option<&str>,
        tau: Option<&str>,
        adapt: Option<&str>,
        has_confidence_head: bool,
        has_dflash2: bool,
        dflash2_default_tau: Option<f32>,
    ) -> Self {
        let default_cum_tau = if !has_confidence_head && has_dflash2 {
            dflash2_default_tau.unwrap_or(Self::DFLASH2_DEFAULT_TAU)
        } else {
            0.5
        };
        match vt {
            None | Some("") => {
                if adapt == Some("0") {
                    DsparkVtPolicy::Ladder
                } else if has_confidence_head {
                    Self::from_env_value_with_default(Some("confidence-slot"), tau, adapt, 0.5)
                } else if has_dflash2 {
                    match dflash2_default_tau {
                        None => DsparkVtPolicy::Ladder,
                        Some(default_tau) => Self::from_env_value_with_default(
                            Some("confidence"),
                            tau,
                            adapt,
                            default_tau,
                        ),
                    }
                } else {
                    DsparkVtPolicy::Ladder
                }
            }
            set => Self::from_env_value_with_default(set, tau, adapt, default_cum_tau),
        }
    }

    /// Env-only parser (no head census): unset = `Ladder`.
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
                         window); unset one (refuse-on-ambiguity)"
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
                 (ladder|confidence|confidence-slot); refusing: a wrong policy \
                 silently reverts the H4 arm (DSPARK-POSTMORTEM-20260820.md)"
            ),
        }
    }

    /// True for every confidence-scheduled arm (accept-rate head or DFlash2 selector-q).
    pub fn is_confidence(&self) -> bool {
        !matches!(self, DsparkVtPolicy::Ladder)
    }

    /// Size this round's verify window from the head's pre-sigmoid slot scores.
    /// `None` under the ladder (the caller keeps its carried `vt`).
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
    /// `None` under the ladder (the caller keeps its carried `vt`).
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

/// DFlash2 selector-confidence cumulative survival window sizing: `probs[k]` is
/// the pre-sample top-1 softmax probability of draft slot `k`. Keeps leading
/// draft slots while `prod_{j<=k} probs[j] >= tau`, returning
/// `vt = (1 + kept).clamp(2, vt_cap)`.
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

/// DFlash2 selector-confidence per-slot prefix window sizing: keeps the longest
/// draft prefix whose every slot satisfies `probs[k] >= tau`, returning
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

/// Extract per-slot peak proposal probability (`max_k q_rows[p, k]`) from
/// DFlash2's sampled selector walk output `[nd, top_k]`. Because row `p` depends
/// only on prefix tokens `0..p-1` and not on the token sampled at slot `p`,
/// gating verify length on this vector preserves exact target sampling
/// distribution at `T > 0`.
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

/// Cumulative survival window sizing from pre-sigmoid slot scores `raws`:
/// `S_k = prod_{j<=k} sigmoid(raws[j])`, keeping leading slots while
/// `S_k >= tau`. Returns `vt = (1 + kept).clamp(2, vt_cap)`.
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

/// Per-slot marginal prefix window sizing from pre-sigmoid slot scores `raws`:
/// keeps the longest draft prefix whose every slot clears `sigmoid(r) >= tau`,
/// returning `vt = (1 + kept).clamp(2, vt_cap)`.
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

/// Reactive ladder's next verify width: one row past this round's `m` accepted
/// drafts plus the anchor, floored at `min(3, vt_cap)` and capped at `vt_cap`.
pub fn ladder_vt(m: usize, vt_cap: usize) -> usize {
    (m + 2).clamp(vt_cap.min(3), vt_cap)
}

/// Leviathan/Chen rejection-sampling prefix walk: accept draft `j` while
/// `u_j * q_j < p_j` (strict, `f64`). `p` and `q` are the filtered target and
/// proposal probabilities of the drafted tokens; `u` are per-slot uniforms.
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

/// Sampled selector walk (`CandidateSelector.select`, `temperature > 0` arm):
/// per draft slot, pair scores over the top-k candidate set become a softmax at
/// `temp` (temperature only), one uniform draws the candidate via fixed-order
/// CDF walk, and the chosen candidate seeds the next slot. Returns
/// `(path, q_chosen[nd], q_rows[nd * top_k])`.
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
    dflash2_walk_sampled_p(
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
        temp,
        1.0,
        uniforms,
    )
}

/// Keep the smallest set of entries whose mass reaches `top_p` (descending, ties by index),
/// zero the rest and renormalize.
fn nucleus(probs: &mut [f32], top_p: f32) {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    let mut acc = 0f64;
    let mut keep = probs.len();
    for (i, &k) in order.iter().enumerate() {
        acc += probs[k] as f64;
        if acc >= top_p as f64 {
            keep = i + 1;
            break;
        }
    }
    let mut z = 0f64;
    for (i, &k) in order.iter().enumerate() {
        if i < keep {
            z += probs[k] as f64;
        } else {
            probs[k] = 0.0;
        }
    }
    for p in probs.iter_mut() {
        *p = (*p as f64 / z) as f32;
    }
}

/// [`dflash2_walk_sampled`] with the proposal truncated to its `top_p` nucleus at each slot.
/// Rejection sampling stays exact for any proposal it samples from; a proposal that leaves
/// out tokens the target's own filter drops wastes less mass.
#[allow(clippy::too_many_arguments)]
pub fn dflash2_walk_sampled_p(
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
    top_p: f32,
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
        // Softmax over the candidate set at temp (f64 internals; recorded probs
        // are the f32 values the CDF walk actually samples from).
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
        let mut probs: Vec<f32> = ex.iter().map(|&e0| (e0 / z) as f32).collect();
        if top_p < 1.0 {
            nucleus(&mut probs, top_p);
        }
        let u = uniforms() as f64;
        let mut acc = 0f64;
        // FP-residue fallback (u >= f32-accumulated mass): choose the max-prob
        // candidate, never a zero-prob one.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    fn logit(p: f32) -> f32 {
        (p / (1.0 - p)).ln()
    }

    #[test]
    fn guard_refuses_sentinel_and_oob_candidates() {
        assert!(dflash2_guard_candidates(&[0, 3, 7], 8, "test").is_ok());
        let err = dflash2_guard_candidates(&[0, TOPK_EMPTY_SLOT], 8, "test").unwrap_err();
        assert!(err.contains("exhausted-slot sentinel"), "{err}");
        let err_oob = dflash2_guard_candidates(&[8], 8, "test").unwrap_err();
        assert!(
            err_oob.contains("outside the selector's 8 columns"),
            "{err_oob}"
        );
    }

    #[test]
    fn greedy_and_sampled_walks_chain_candidates_and_match_at_tiny_temp() {
        let vocab = 4usize;
        let rank = 2usize;
        let top_k = 2usize;
        let nd = 2usize;
        let pred = bf16(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.0]);
        let succ = bf16(&[0.0, 1.0, 1.0, 0.0, 0.5, 0.5, 0.0, -1.0]);
        let unary = [0.0f32, 0.1, 0.0, 0.0];
        let cand = [0u32, 1, 2, 3];
        let hproj = [1.0f32, 1.0, 1.0, 1.0];

        let (greedy_path, greedy_q) = dflash2_walk_greedy_q(
            &pred, &succ, vocab, rank, top_k, &unary, &cand, &hproj, 0, nd,
        );
        assert_eq!(
            greedy_path,
            dflash2_walk_greedy(
                &pred, &succ, vocab, rank, top_k, &unary, &cand, &hproj, 0, nd
            )
        );
        assert_eq!(greedy_q.len(), nd);
        assert!(greedy_q.iter().all(|&q| q > 0.0 && q <= 1.0));

        let (sampled_path, sampled_q, q_rows) = dflash2_walk_sampled(
            &pred,
            &succ,
            vocab,
            rank,
            top_k,
            &unary,
            &cand,
            &hproj,
            0,
            nd,
            1e-4,
            &mut || 0.5f32,
        );
        assert_eq!(sampled_path, greedy_path);
        assert_eq!(sampled_q.len(), nd);
        assert_eq!(
            dflash2_sampled_max_probs(&q_rows, nd, top_k),
            vec![1.0, 1.0]
        );
        // u = 1.0 hits FP-residue fallback and still picks a finite valid candidate.
        let (fallback_path, fallback_q, _) = dflash2_walk_sampled(
            &pred,
            &succ,
            vocab,
            rank,
            top_k,
            &unary,
            &cand,
            &hproj,
            0,
            nd,
            1.0,
            &mut || 1.0f32,
        );
        assert_eq!(fallback_path.len(), nd);
        assert!(fallback_q.iter().all(|&q| q > 0.0 && q <= 1.0));
    }

    #[test]
    fn policy_and_harvest_refusals_and_name_roundtrips() {
        assert_eq!(
            DsparkHarvest::from_name(DsparkHarvest::Dflash.name()),
            Some(DsparkHarvest::Dflash)
        );
        assert_eq!(
            DsparkHarvest::from_name(DsparkHarvest::Dspark.name()),
            Some(DsparkHarvest::Dspark)
        );
        assert_eq!(DsparkHarvest::from_name("unknown"), None);
        assert_eq!(DsparkHarvest::Dflash.trained_offset_of_row(2), 2);
        assert_eq!(DsparkHarvest::Dspark.trained_offset_of_row(2), 3);
        assert!(
            std::panic::catch_unwind(|| DsparkHarvest::for_family_value(
                true,
                Some("dspark"),
                false
            ))
            .is_err()
        );
        assert!(std::panic::catch_unwind(|| DsparkHarvest::from_env_value(Some("bogus"))).is_err());
        assert!(
            std::panic::catch_unwind(|| DsparkVtPolicy::from_env_value(
                Some("confidence"),
                None,
                Some("0")
            ))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| DsparkVtPolicy::from_env_value(
                Some("confidence"),
                Some("1.5"),
                None
            ))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| DsparkVtPolicy::from_env_value(
                Some("unknown"),
                None,
                None
            ))
            .is_err()
        );
        assert!(!DsparkVtPolicy::Ladder.is_confidence());
        assert!(DsparkVtPolicy::Confidence { tau: 0.25 }.is_confidence());
        assert_eq!(DsparkVtPolicy::Ladder.size_window(&[1.0], 8), None);
        assert_eq!(DsparkVtPolicy::Ladder.size_window_probs(&[0.9], 8), None);
    }

    #[test]
    fn harvest_census_and_accept_prefix_alignment() {
        assert!(dspark_strategy_census(
            r#"{"architectures": ["Qwen3DSparkModel"]}"#
        ));
        assert!(dspark_strategy_census(
            r#"{"dflash_config": {"projector_type": "dspark"}}"#
        ));
        assert!(!dspark_strategy_census(
            r#"{"architectures": ["Qwen3DFlashModel"]}"#
        ));

        assert_eq!(
            DsparkHarvest::for_family_value(true, None, true),
            DsparkHarvest::Dflash
        );
        assert_eq!(
            DsparkHarvest::for_family_value(false, None, true),
            DsparkHarvest::Dspark
        );
        assert_eq!(DsparkHarvest::Dspark.first_row(), 0);
        assert_eq!(DsparkHarvest::Dflash.first_row(), 1);
        assert_eq!(DsparkHarvest::Dspark.n_drafts(7), 7);
        assert_eq!(DsparkHarvest::Dflash.n_drafts(7), 6);
        assert_eq!(dspark_accept_prefix(&[10, 11, 12, 99], &[11, 12, 13], 4), 2);
    }

    #[test]
    fn verify_window_policies_and_rejection_accept_len() {
        let raws: Vec<f32> = [0.9, 0.8, 0.9, 0.9, 0.9, 0.9, 0.9]
            .iter()
            .map(|&p| logit(p))
            .collect();
        assert_eq!(dspark_confidence_vt(&raws, 0.5, 8), 6);
        assert_eq!(dspark_slot_confidence_vt(&raws, 0.5, 8), 8);
        assert_eq!(dflash2_selector_cum_vt(&[0.8, 0.7, 0.5, 0.8], 0.25, 8), 4);
        assert_eq!(dflash2_selector_slot_vt(&[0.9, 0.6, 0.4, 0.95], 0.5, 8), 3);
        assert_eq!(ladder_vt(0, 8), 3);
        assert_eq!(ladder_vt(0, 2), 2);
        assert_eq!(
            DsparkVtPolicy::resolve_for_draft_value(None, None, None, false, true),
            DsparkVtPolicy::Confidence {
                tau: DsparkVtPolicy::DFLASH2_DEFAULT_TAU
            }
        );
        assert_eq!(
            rejection_accept_len(&[0.8, 0.5, 0.2], &[0.8, 0.8, 0.8], &[0.5, 0.6, 0.5]),
            2
        );
    }
}
