//! DGX Spark / GB10 (`memra-spark`) target-scoped engine hooks.
//!
//! Compiled only when feature `pkg-spark` is enabled. Edits here gate only on `gb10` (`sm_121a`).

pub use memra_profile::target_spark::{ADOPTIONS, SPEC, admits, adoptions, resolve};
