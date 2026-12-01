//! Pure-CPU speculative decoding primitives for Memra.
//!
//! `memra-spec` carries the CUDA-free algorithms shared between the CPU oracle
//! (`memra-gguf`) and the GPU serving runtime (`memra-engine`):
//!
//! - [`oracle`]: family-agnostic greedy propose-then-verify arbitration loop
//!   (sequential and batched with commit/rollback parity).
//! - [`dspark`]: DSpark / DFlash / DFlash2 harvest alignment, checkpoint
//!   training-strategy census, verify-window policies (`Ladder`, `Confidence`,
//!   `ConfidenceSlot`), greedy and sampled candidate-selector walks, and
//!   Leviathan/Chen rejection-sampling prefix acceptance.
//! - [`ring`]: draft-KV sliding-window ring compaction/grow/rewind planning
//!   and 256-row tap-batch carry scheduling.

pub mod dspark;
pub mod oracle;
pub mod ring;

pub use dspark::{
    DsparkHarvest, DsparkVtPolicy, TOPK_EMPTY_SLOT, dflash2_guard_candidates,
    dflash2_sampled_max_probs, dflash2_selector_cum_vt, dflash2_selector_slot_vt,
    dflash2_walk_greedy, dflash2_walk_greedy_q, dflash2_walk_sampled, dspark_accept_prefix,
    dspark_confidence_vt, dspark_slot_confidence_vt, dspark_strategy_census, ladder_vt,
    rejection_accept_len,
};
pub use oracle::{
    OracleDrafter, Proposal, SpecRound, SpecRunOut, TrunkOracle, TrunkOracleBatched,
    run_spec_greedy, run_spec_greedy_batched,
};
pub use ring::{
    RingPlan, TapBatchCarry, TapBatchOp, dkv_rewind_refusal, ring_keep_plan, ring_plan,
};
