//! Target-scoped engine staging modules (`memra-5090`, `memra-6k`, `memra-spark`).
//!
//! Hardware-exclusive experiments, dispatch overrides and staged mechanisms live under the
//! matching target submodule and compile only when that package's Cargo feature (`pkg-5090`,
//! `pkg-6k`, `pkg-spark`) is enabled. `tools/change-impact.toml` isolates each submodule to its
//! own hardware device class, so introducing a new optimization on one card never blocks or
//! alters the other two packages. Once a mechanism is validated across targets, promote it into
//! shared `memra-engine` behind a `memra_profile::EngineProfile` field.

#[cfg(feature = "pkg-5090")]
pub mod rtx5090;
#[cfg(feature = "pkg-6k")]
pub mod rtx6k;
#[cfg(feature = "pkg-spark")]
pub mod spark;
