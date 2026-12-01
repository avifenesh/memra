# Hardware packages built on top of memra core (2026-12-01)

**Status:** Adopted.

## Problem

Memra runs across three distinct Blackwell hardware classes with different VRAM topologies,
memory bandwidths, host architectures and qualification availability:

- **RTX 5090** (`sm_120a`, x86_64, 24-32 GB GDDR7, single card)
- **RTX PRO 6000 Blackwell** (`sm_120a`, x86_64, 96 GB GDDR7, Workstation / Max-Q / Server,
  up to 8 cards with TP/EP/PP)
- **DGX Spark / GB10** (`sm_121a`, aarch64, 128 GB unified LPDDR5x memory)

Previously, all three shared one lockstep package (`memra-server` + `memra-engine`) with
hardware defaults scattered across device-name checks in `worker.rs`, `tier_transfer.rs`,
`moe_cache.rs`, `mmq_ffi.rs`, `kv_vmm.rs`, `admit_memory.rs` and `handoff_io.rs`. Adding a
measured optimization on one card (such as DFlash2 selector-confidence verify-window sizing
on the RTX 5090) either pushed an unmeasured default onto the other two cards or blocked
landing until every target box was free.

## Decision

Split the user-facing hardware surface into three packages built on top of the shared `memra`
core workspace crates:

1. **`memra-profile` (core contract crate, pure Rust, zero CUDA):**
   - Defines `HardwarePackageId`, `DetectedGpu`, `HardwareProfile`, `EngineProfile`,
     `ServerProfile`, `FeatureAdoption`, `PackageSpec` and `HardwareProfile::baseline()`.
   - Splits target profiles into three compile-gated modules (`target_5090.rs`, `target_6k.rs`,
     `target_spark.rs`) behind Cargo features `pkg-5090`, `pkg-6k` and `pkg-spark`.
   - Core `memra-engine` and `memra-server` read `HardwareProfile` instead of duplicating
     card-name conditionals.

2. **Three hardware packages built on top of core:**
   - `crates/memra-5090` (binary `memra-5090`, features `pkg-5090`, target `sm_120a`)
   - `crates/memra-6k` (binary `memra-6k`, features `pkg-6k`, target `sm_120a`)
   - `crates/memra-spark` (binary `memra-spark`, features `pkg-spark`, target `sm_121a`)
   - Each package enables only its own target feature on `memra-profile`, `memra-engine` and
     `memra-server` (`default-features = false, features = ["pkg-<hw>"]`), so another
     hardware's target module is not even compiled into its binary.
   - Each binary installs its `PackageSpec` at startup, enforces a fail-closed GPU guard that
     names the right package on mismatch, exposes `features [--json]`, `check [--json]`,
     `matrix` and `serve`, and owns its own explicit `[package].version` and
     `cargo-binstall` artifact URL.
   - Generic `memra-server` remains available with all three features enabled by default so
     existing scripts and diagnostic binaries continue working unchanged.

3. **Target-isolated staging and change-impact gating:**
   - `crates/memra-engine/src/targets/{rtx5090,rtx6k,spark}.rs` and
     `crates/memra-engine/cu/targets/{rtx5090,rtx6k,spark}/` give hardware-exclusive engine
     work a compile-gated staging home.
   - `tools/change-impact.toml` and `tools/change_impact.py` isolate each hardware package,
     its profile file and its staging directory to its own target and device class:
     - `memra-5090` / `target_5090.rs` / `targets/rtx5090` -> `sm_120a` + `rtx5090` only.
     - `memra-6k` / `target_6k.rs` / `targets/rtx6k` -> `sm_120a` + `rtxpro6000` only.
     - `memra-spark` / `target_spark.rs` / `targets/spark` -> `sm_121a` + `gb10` only.

4. **Independent per-package releases:**
   - Tagging `memra-5090-vX.Y.Z`, `memra-6k-vX.Y.Z` or `memra-spark-vX.Y.Z` runs
     `tools/package-release-guard.sh`, verifies content-bound `tools/cell_evidence.py`
     battery + serving + perf evidence from that package's own device class only, and
     publishes that package's tarball through `.github/workflows/release-package.yml`.

## Feature promotion lifecycle (introduce on one, adopt when ready)

1. **Introduce in core (inert baseline) or target staging:** Add the typed knob to
   `HardwareProfile` with the conservative default in `HardwareProfile::baseline()`, or stage
   a hardware-exclusive kernel/hook under `targets/<hw>/`.
2. **Adopt on the measured hardware package:** Flip the knob on in that package's target
   profile (for example `target_5090.rs` sets `dflash2_verify_window = SelectorQ { tau_milli: 250 }`
   while `target_6k.rs` and `target_spark.rs` keep `Ladder` as `Pending`), bank cell evidence
   for that device only, and ship.
3. **Adopt on other packages once measured:** When another card is free and its interleaved
   A/B passes, flip the knob on in that package's profile (`target_6k.rs` or `target_spark.rs`)
   with cell evidence from that device alone.

## Rejected alternatives

- **Four separate Git repositories:** Forces publishing `memra` core crates to crates.io before
  shipping any hardware-package change, duplicates `tools/` and `research/`, and turns every
  shared `ModelPlan` or serving refactor into four synchronized PRs.
- **Unconditional global defaults:** Either breaks unmeasured cards or blocks shipping a
  verified win on one card whenever another card is unavailable.
