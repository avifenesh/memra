//! RTX PRO 6000 Blackwell (`memra-6k`) target-scoped engine hooks.
//!
//! Compiled only when feature `pkg-6k` is enabled. Edits here gate only on `rtxpro6000` (`sm_120a`).

pub use memra_profile::target_6k::{ADOPTIONS, SPEC, admits, adoptions, resolve};
