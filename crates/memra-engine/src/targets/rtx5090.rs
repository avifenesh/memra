//! RTX 5090 (`memra-5090`) target-scoped engine hooks.
//!
//! Compiled only when feature `pkg-5090` is enabled. Edits here gate only on `rtx5090` (`sm_120a`).

pub use memra_profile::target_5090::{ADOPTIONS, SPEC, admits, adoptions, resolve};
