//! Pure-CPU request admission control for Memra.
//!
//! `memra-admit` owns the CUDA-free, HTTP-free admission math used by
//! `memra-server`:
//!
//! - [`memory`]: memory-shaped admission (open-output context charge, tier
//!   fit/demote/defer/refuse verdicts, retry-after clamping, structured boot
//!   and verdict log lines).
//! - [`predict`]: predictive shadow/enforced KV admission book, per-tenant/model
//!   completion-length quantile estimator, context cache sizing, and first-token
//!   wait feasibility checks.
//! - [`dsv4`]: multi-device and host-tier DeepSeek-V4 route admission loop,
//!   per-device shortfall aggregation, and fitting-capacity binary search.

pub mod dsv4;
pub mod memory;
pub mod predict;
