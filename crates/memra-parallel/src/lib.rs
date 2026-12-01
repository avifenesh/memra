//! Pure-CPU multi-GPU parallel topology planning and MoE expert placement maps
//! for Memra.
//!
//! `memra-parallel` carries the CUDA-free planning and contract-validation half
//! of `memra-engine`'s multi-card execution surface:
//!
//! - [`parallel`]: `HardwareTarget`, `ModelParallelContract`, TP/PP/EP topology
//!   validation, checkpoint residency cost estimation, automatic placement
//!   selection, and preflight layer plans.
//! - [`ep_map`]: measured MoE expert-parallel rank-ownership maps
//!   (`memra-ep-map-v1`), env resolution, and layer-cover validation.

pub mod ep_map;
pub mod parallel;
