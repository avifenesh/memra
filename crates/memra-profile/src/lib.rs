//! Hardware profile contract and per-package feature adoption ledger for `memra`.
//!
//! `memra` splits hardware-specific defaults, guards and staged optimizations into three
//! packages built on top of the shared core crates:
//!
//! - `memra-5090`: RTX 5090 / consumer Blackwell (`sm_120a`, x86_64)
//! - `memra-6k`: RTX PRO 6000 Blackwell Workstation, Max-Q and Server (`sm_120a`, x86_64)
//! - `memra-spark`: DGX Spark / GB10 unified memory (`sm_121a`, aarch64)
//!
//! Core crates (`memra-engine`, `memra-server`) read a typed [`HardwareProfile`] instead of
//! scattering card-name checks across hot paths. A new mechanism lands in core behind a
//! conservative [`HardwareProfile::baseline`] default, flips on in the hardware package where
//! it was measured, and is adopted by the other hardware packages once their own receipts pass.

use std::fmt;
use std::sync::OnceLock;

use serde::Serialize;

#[cfg(feature = "pkg-5090")]
pub mod target_5090;
#[cfg(feature = "pkg-6k")]
pub mod target_6k;
#[cfg(feature = "pkg-spark")]
pub mod target_spark;

/// Identifies one hardware-targeted package built on top of `memra` core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum HardwarePackageId {
    Rtx5090,
    Rtx6k,
    Spark,
    Generic,
}

impl HardwarePackageId {
    pub const fn package_name(self) -> &'static str {
        match self {
            Self::Rtx5090 => "memra-5090",
            Self::Rtx6k => "memra-6k",
            Self::Spark => "memra-spark",
            Self::Generic => "memra-server",
        }
    }

    pub const fn binary_name(self) -> &'static str {
        self.package_name()
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Rtx5090 => "NVIDIA GeForce RTX 5090",
            Self::Rtx6k => "NVIDIA RTX PRO 6000 Blackwell",
            Self::Spark => "NVIDIA DGX Spark (GB10)",
            Self::Generic => "Generic CUDA device",
        }
    }

    pub const fn cuda_target(self) -> &'static str {
        match self {
            Self::Rtx5090 | Self::Rtx6k => "120a",
            Self::Spark => "121a",
            Self::Generic => "auto",
        }
    }

    pub const fn host_arch(self) -> &'static str {
        match self {
            Self::Rtx5090 | Self::Rtx6k => "x86_64",
            Self::Spark => "aarch64",
            Self::Generic => "any",
        }
    }
}

impl fmt::Display for HardwarePackageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.package_name())
    }
}

/// Hardware attributes discovered from the CUDA driver (or supplied by pure CPU tests).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DetectedGpu {
    pub name: String,
    pub compute_cap_major: i32,
    pub compute_cap_minor: i32,
    pub sm_count: i32,
    pub unified_memory: bool,
    pub multi_device: bool,
}

impl DetectedGpu {
    /// Construct a minimal descriptor from a device name alone (for name-keyed queries and tests).
    pub fn from_name(name: impl Into<String>) -> Self {
        let name = name.into();
        let unified_memory = name.contains("GB10");
        let (compute_cap_major, compute_cap_minor) = if unified_memory {
            (12, 1)
        } else if name.contains("RTX 5090")
            || (name.contains("RTX PRO 6000") && name.contains("Blackwell"))
        {
            (12, 0)
        } else {
            (0, 0)
        };
        let sm_count = if unified_memory {
            48
        } else if name.contains("RTX 5090") && name.contains("Laptop") {
            82
        } else if name.contains("RTX 5090") {
            170
        } else if name.contains("RTX PRO 6000") && name.contains("Blackwell") {
            188
        } else {
            0
        };
        Self {
            name,
            compute_cap_major,
            compute_cap_minor,
            sm_count,
            unified_memory,
            multi_device: false,
        }
    }

    pub fn with_multi_device(mut self, multi_device: bool) -> Self {
        self.multi_device = multi_device;
        self
    }

    pub fn with_unified_memory(mut self, unified_memory: bool) -> Self {
        self.unified_memory = unified_memory;
        self
    }

    pub fn with_sm_count(mut self, sm_count: i32) -> Self {
        self.sm_count = sm_count;
        self
    }

    pub fn with_compute_cap(mut self, major: i32, minor: i32) -> Self {
        self.compute_cap_major = major;
        self.compute_cap_minor = minor;
        self
    }

    pub fn is_rtx_5090(&self) -> bool {
        self.name.contains("RTX 5090")
    }

    pub fn is_rtx_5090_laptop(&self) -> bool {
        self.is_rtx_5090() && self.name.contains("Laptop")
    }

    pub fn is_rtx_pro_6000_blackwell(&self) -> bool {
        self.name.contains("RTX PRO 6000") && self.name.contains("Blackwell")
    }

    /// Full-power RTX PRO 6000 Blackwell Workstation Edition (600 W), excluding Max-Q and Server.
    pub fn is_pro6000_workstation(&self) -> bool {
        self.is_rtx_pro_6000_blackwell()
            && self.name.contains("Workstation")
            && !self.name.contains("Max-Q")
    }

    pub fn is_pro6000_max_q(&self) -> bool {
        self.is_rtx_pro_6000_blackwell() && self.name.contains("Max-Q")
    }

    pub fn is_gb10(&self) -> bool {
        self.name.contains("GB10")
            || (self.compute_cap_major == 12 && self.compute_cap_minor == 1 && self.unified_memory)
    }

    /// The first-class hardware package that owns this device, if any.
    pub fn recommended_package(&self) -> Option<HardwarePackageId> {
        if self.is_rtx_pro_6000_blackwell() {
            Some(HardwarePackageId::Rtx6k)
        } else if self.is_rtx_5090() {
            Some(HardwarePackageId::Rtx5090)
        } else if self.is_gb10() {
            Some(HardwarePackageId::Spark)
        } else {
            None
        }
    }
}

/// Default verify-window sizing policy for head-less DFlash2 checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "mode", rename_all = "kebab-case")]
pub enum Dflash2VerifyWindowPolicy {
    /// Shipped reactive accepted+1 ladder.
    Ladder,
    /// Cumulative survival sizing (`prod q_j >= tau`) from pre-sample selector probabilities.
    /// Stored in thousandths (e.g. `250` = `0.25`) so the profile stays `Eq`.
    SelectorQ { tau_milli: u16 },
}

impl Dflash2VerifyWindowPolicy {
    pub const fn selector_q_025() -> Self {
        Self::SelectorQ { tau_milli: 250 }
    }

    pub fn tau(self) -> Option<f32> {
        match self {
            Self::Ladder => None,
            Self::SelectorQ { tau_milli } => Some(f32::from(tau_milli) / 1000.0),
        }
    }
}

/// Host pinned-memory allocation policy for KV tier transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PinnedHostKind {
    WriteCombined,
    Cached,
}

/// Where on-demand VMM KV grows execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum VmmGrowPolicy {
    Helper,
    Inline,
}

/// Deep flash-attention split-K ladder selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum FaDeepPolicy {
    Standard,
    Gb10DeepRung,
}

/// Host-tier handoff export writer policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum HandoffIoPolicy {
    Buffered,
    Direct,
}

/// Device-side penalty default coverage by model class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum DevPenaltyScope {
    Off,
    DenseQwen35,
    DenseAndMoeQwen35,
}

/// Engine-side hardware policy knobs read by `memra-engine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct EngineProfile {
    pub dflash2_verify_window: Dflash2VerifyWindowPolicy,
    pub f8f4_prefill_default: bool,
    pub fa_deep_policy: FaDeepPolicy,
    pub pinned_host_kind: PinnedHostKind,
    pub vmm_grow_policy: VmmGrowPolicy,
    pub vmm_grow_source: &'static str,
    pub moe_in_token_prefetch: bool,
    pub moe_in_token_prefetch_source: &'static str,
    pub multi_card_distributed_qualified: bool,
    pub max_cards: usize,
}

/// Server-side hardware policy knobs read by `memra-server`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ServerProfile {
    pub kv_vmm_planes: bool,
    pub admit_vmm_memory: bool,
    pub admit_vmm_source: &'static str,
    pub handoff_io: HandoffIoPolicy,
    pub dspark_restore_default: bool,
    pub park_compact: bool,
    pub prefill_held_charge: bool,
    pub spec_k_cold_long_measured: bool,
    pub spec_cost_fits_draft_step: bool,
    pub batch_oom_recover: bool,
    pub admit_w_release: bool,
    pub serve_devpenalty: DevPenaltyScope,
    pub unified_request_timeouts: bool,
}

/// Resolved hardware profile handed to `memra-engine` and `memra-server`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct HardwareProfile {
    pub package: HardwarePackageId,
    pub variant: &'static str,
    pub engine: EngineProfile,
    pub server: ServerProfile,
}

impl HardwareProfile {
    /// Conservative baseline profile used for unqualified devices and newly added opt-in
    /// mechanisms before a hardware package adopts them.
    pub const fn baseline() -> Self {
        Self {
            package: HardwarePackageId::Generic,
            variant: "generic-baseline",
            engine: EngineProfile {
                dflash2_verify_window: Dflash2VerifyWindowPolicy::Ladder,
                f8f4_prefill_default: false,
                fa_deep_policy: FaDeepPolicy::Standard,
                pinned_host_kind: PinnedHostKind::WriteCombined,
                vmm_grow_policy: VmmGrowPolicy::Helper,
                vmm_grow_source: "no-receipt-default",
                moe_in_token_prefetch: false,
                moe_in_token_prefetch_source: "no-receipt-default",
                multi_card_distributed_qualified: false,
                max_cards: 1,
            },
            server: ServerProfile {
                kv_vmm_planes: false,
                admit_vmm_memory: false,
                admit_vmm_source: "not the receipted card",
                handoff_io: HandoffIoPolicy::Buffered,
                dspark_restore_default: false,
                park_compact: false,
                prefill_held_charge: false,
                spec_k_cold_long_measured: false,
                spec_cost_fits_draft_step: false,
                batch_oom_recover: false,
                admit_w_release: false,
                serve_devpenalty: DevPenaltyScope::Off,
                unified_request_timeouts: false,
            },
        }
    }
}

/// Adoption state of one core capability inside a hardware package.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "kebab-case")]
pub enum AdoptionStatus {
    Adopted {
        receipt: &'static str,
    },
    AdoptedVariant {
        variant: &'static str,
        receipt: &'static str,
    },
    Pending {
        reason: &'static str,
    },
    NotApplicable {
        reason: &'static str,
    },
}

impl AdoptionStatus {
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Adopted { .. } => "ADOPTED",
            Self::AdoptedVariant { .. } => "ADOPTED(variant)",
            Self::Pending { .. } => "PENDING",
            Self::NotApplicable { .. } => "N/A",
        }
    }

    pub const fn detail(self) -> &'static str {
        match self {
            Self::Adopted { receipt } => receipt,
            Self::AdoptedVariant { receipt, .. } => receipt,
            Self::Pending { reason } => reason,
            Self::NotApplicable { reason } => reason,
        }
    }
}

/// One row of a hardware package's feature adoption ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FeatureAdoption {
    pub id: &'static str,
    pub summary: &'static str,
    pub status: AdoptionStatus,
}

/// Failure from a hardware package's admission guard or registration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileError {
    pub package: HardwarePackageId,
    pub message: String,
}

impl ProfileError {
    pub fn wrong_hardware(expected: HardwarePackageId, gpu: &DetectedGpu) -> Self {
        let hint = match gpu.recommended_package() {
            Some(rec) if rec != expected => format!(
                "use the `{}` package for this hardware instead",
                rec.package_name()
            ),
            _ => "run the generic `memra-server` package on unlisted hardware".to_string(),
        };
        Self {
            package: expected,
            message: format!(
                "{} refuses device {:?} (compute {}.{}, sm={}, unified={}): expected {} (sm_{}); {}",
                expected.package_name(),
                gpu.name,
                gpu.compute_cap_major,
                gpu.compute_cap_minor,
                gpu.sm_count,
                gpu.unified_memory,
                expected.display_name(),
                expected.cuda_target(),
                hint
            ),
        }
    }

    pub fn conflict(installed: HardwarePackageId, attempted: HardwarePackageId) -> Self {
        Self {
            package: attempted,
            message: format!(
                "cannot install hardware package `{}` after `{}` is already active in this process",
                attempted.package_name(),
                installed.package_name()
            ),
        }
    }
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ProfileError {}

/// Static contract exported by each hardware package (`memra-5090`, `memra-6k`, `memra-spark`).
#[derive(Clone, Copy)]
pub struct PackageSpec {
    pub package: HardwarePackageId,
    pub required_cuda_target: &'static str,
    pub supported_host_arch: &'static str,
    pub admits: fn(&DetectedGpu) -> Result<(), ProfileError>,
    pub resolve: fn(&DetectedGpu) -> Result<HardwareProfile, ProfileError>,
    pub adoptions: fn() -> &'static [FeatureAdoption],
}

static ACTIVE_PACKAGE: OnceLock<&'static PackageSpec> = OnceLock::new();

/// Install the active hardware package for the current process.
///
/// Called once at startup by `memra-5090`, `memra-6k` and `memra-spark` before initializing
/// `memra-engine` or `memra-server`. Re-installing the same package is a no-op; installing a
/// different package fails closed.
pub fn install_package_spec(spec: &'static PackageSpec) -> Result<(), ProfileError> {
    if let Some(existing) = ACTIVE_PACKAGE.get() {
        if existing.package == spec.package {
            return Ok(());
        }
        return Err(ProfileError::conflict(existing.package, spec.package));
    }
    let _ = ACTIVE_PACKAGE.set(spec);
    let installed = ACTIVE_PACKAGE.get().expect("just initialized");
    if installed.package == spec.package {
        Ok(())
    } else {
        Err(ProfileError::conflict(installed.package, spec.package))
    }
}

/// The hardware package installed for this process, if launched via a dedicated hardware binary.
pub fn installed_package_spec() -> Option<&'static PackageSpec> {
    ACTIVE_PACKAGE.get().copied()
}

/// Resolve the active [`HardwareProfile`] for a detected GPU.
///
/// - When launched via a dedicated hardware package (`memra-5090`, `memra-6k`, `memra-spark`),
///   enforces that package's fail-closed admission guard and resolves strictly through that
///   package's profile.
/// - When launched via the generic `memra-server` or engine diagnostic binaries, auto-dispatches
///   to the matching compiled hardware target profile (or [`HardwareProfile::baseline`]).
pub fn resolve_active(gpu: &DetectedGpu) -> Result<HardwareProfile, ProfileError> {
    if let Some(spec) = installed_package_spec() {
        (spec.admits)(gpu)?;
        return (spec.resolve)(gpu);
    }
    Ok(resolve_auto(gpu))
}

/// Resolve a profile automatically from the detected GPU across all compiled target modules.
pub fn resolve_auto(gpu: &DetectedGpu) -> HardwareProfile {
    let _ = gpu;
    #[cfg(feature = "pkg-6k")]
    if (target_6k::SPEC.admits)(gpu).is_ok()
        && let Ok(profile) = (target_6k::SPEC.resolve)(gpu)
    {
        return profile;
    }
    #[cfg(feature = "pkg-5090")]
    if (target_5090::SPEC.admits)(gpu).is_ok()
        && let Ok(profile) = (target_5090::SPEC.resolve)(gpu)
    {
        return profile;
    }
    #[cfg(feature = "pkg-spark")]
    if (target_spark::SPEC.admits)(gpu).is_ok()
        && let Ok(profile) = (target_spark::SPEC.resolve)(gpu)
    {
        return profile;
    }
    HardwareProfile::baseline()
}

/// Return every hardware package spec compiled into this build.
pub fn all_compiled_specs() -> Vec<&'static PackageSpec> {
    vec![
        #[cfg(feature = "pkg-5090")]
        &target_5090::SPEC,
        #[cfg(feature = "pkg-6k")]
        &target_6k::SPEC,
        #[cfg(feature = "pkg-spark")]
        &target_spark::SPEC,
    ]
}

/// Serializable view of a package's metadata and feature adoption table.
#[derive(Debug, Serialize)]
pub struct PackageReport {
    pub package: HardwarePackageId,
    pub display_name: &'static str,
    pub required_cuda_target: &'static str,
    pub supported_host_arch: &'static str,
    pub features: &'static [FeatureAdoption],
}

impl PackageReport {
    pub fn from_spec(spec: &PackageSpec) -> Self {
        Self {
            package: spec.package,
            display_name: spec.package.display_name(),
            required_cuda_target: spec.required_cuda_target,
            supported_host_arch: spec.supported_host_arch,
            features: (spec.adoptions)(),
        }
    }
}

/// Render a human-readable adoption report for one hardware package.
pub fn render_adoption_table(spec: &PackageSpec) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "{} ({}, target sm_{}, arch {})\n",
        spec.package.package_name(),
        spec.package.display_name(),
        spec.required_cuda_target,
        spec.supported_host_arch
    ));
    for row in (spec.adoptions)() {
        let variant_note = match row.status {
            AdoptionStatus::AdoptedVariant { variant, .. } => format!(" [{variant}]"),
            _ => String::new(),
        };
        out.push_str(&format!(
            "  {:<28} {:<16}{}  {}\n",
            row.id,
            row.status.short_label(),
            variant_note,
            row.status.detail()
        ));
    }
    out
}

/// Render a JSON adoption report for one hardware package.
pub fn render_adoption_json(spec: &PackageSpec) -> String {
    serde_json::to_string_pretty(&PackageReport::from_spec(spec))
        .expect("PackageReport serialization cannot fail")
}

/// Render a side-by-side feature adoption matrix across all compiled hardware packages.
pub fn render_matrix() -> String {
    let specs = all_compiled_specs();
    if specs.is_empty() {
        return "no hardware package specs compiled\n".to_string();
    }
    let mut ids: Vec<&'static str> = Vec::new();
    for spec in &specs {
        for row in (spec.adoptions)() {
            if !ids.contains(&row.id) {
                ids.push(row.id);
            }
        }
    }
    let mut out = format!("{:<28}", "feature");
    for spec in &specs {
        out.push_str(&format!("  {:<18}", spec.package.package_name()));
    }
    out.push('\n');
    for id in ids {
        out.push_str(&format!("{:<28}", id));
        for spec in &specs {
            let label = (spec.adoptions)()
                .iter()
                .find(|r| r.id == id)
                .map_or("MISSING", |r| r.status.short_label());
            out.push_str(&format!("  {:<18}", label));
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_keeps_every_opt_in_feature_conservative() {
        let b = HardwareProfile::baseline();
        assert_eq!(b.package, HardwarePackageId::Generic);
        assert_eq!(
            b.engine.dflash2_verify_window,
            Dflash2VerifyWindowPolicy::Ladder
        );
        assert!(!b.engine.f8f4_prefill_default);
        assert_eq!(b.engine.fa_deep_policy, FaDeepPolicy::Standard);
        assert_eq!(b.engine.pinned_host_kind, PinnedHostKind::WriteCombined);
        assert_eq!(b.engine.vmm_grow_policy, VmmGrowPolicy::Helper);
        assert!(!b.engine.moe_in_token_prefetch);
        assert!(!b.engine.multi_card_distributed_qualified);
        assert_eq!(b.engine.max_cards, 1);
        assert!(!b.server.kv_vmm_planes);
        assert!(!b.server.admit_vmm_memory);
        assert_eq!(b.server.handoff_io, HandoffIoPolicy::Buffered);
        assert!(!b.server.dspark_restore_default);
        assert!(!b.server.park_compact);
        assert!(!b.server.prefill_held_charge);
        assert!(!b.server.spec_k_cold_long_measured);
        assert!(!b.server.spec_cost_fits_draft_step);
        assert!(!b.server.batch_oom_recover);
        assert!(!b.server.admit_w_release);
        assert_eq!(b.server.serve_devpenalty, DevPenaltyScope::Off);
        assert!(!b.server.unified_request_timeouts);
    }

    #[test]
    fn unknown_card_resolves_to_baseline() {
        let h100 = DetectedGpu::from_name("NVIDIA H100 80GB HBM3");
        assert_eq!(h100.recommended_package(), None);
        assert_eq!(resolve_auto(&h100), HardwareProfile::baseline());
    }

    #[cfg(all(feature = "pkg-5090", feature = "pkg-6k", feature = "pkg-spark"))]
    #[test]
    fn all_three_packages_report_same_feature_id_set() {
        let specs = all_compiled_specs();
        assert_eq!(specs.len(), 3);
        let base_ids: Vec<&str> = (specs[0].adoptions)().iter().map(|r| r.id).collect();
        for spec in &specs[1..] {
            let ids: Vec<&str> = (spec.adoptions)().iter().map(|r| r.id).collect();
            assert_eq!(
                ids,
                base_ids,
                "{} adoption ledger diverged from {}",
                spec.package.package_name(),
                specs[0].package.package_name()
            );
        }
    }

    #[cfg(all(feature = "pkg-5090", feature = "pkg-6k", feature = "pkg-spark"))]
    #[test]
    fn dflash2_selector_vt_is_adopted_on_5090_and_pending_on_6k_and_spark() {
        let p5090 = resolve_auto(&DetectedGpu::from_name(
            "NVIDIA GeForce RTX 5090 Laptop GPU",
        ));
        let p6k = resolve_auto(&DetectedGpu::from_name(
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        ));
        let pspark = resolve_auto(&DetectedGpu::from_name("NVIDIA GB10"));

        assert_eq!(
            p5090.engine.dflash2_verify_window,
            Dflash2VerifyWindowPolicy::selector_q_025()
        );
        assert_eq!(
            p6k.engine.dflash2_verify_window,
            Dflash2VerifyWindowPolicy::Ladder
        );
        assert_eq!(
            pspark.engine.dflash2_verify_window,
            Dflash2VerifyWindowPolicy::Ladder
        );
    }

    #[cfg(all(feature = "pkg-5090", feature = "pkg-6k", feature = "pkg-spark"))]
    #[test]
    fn guards_fail_closed_across_packages_and_name_recommended_package() {
        let g5090 = DetectedGpu::from_name("NVIDIA GeForce RTX 5090 Laptop GPU");
        let g6k = DetectedGpu::from_name("NVIDIA RTX PRO 6000 Blackwell Workstation Edition");
        let gspark = DetectedGpu::from_name("NVIDIA GB10");

        let err = (target_5090::SPEC.admits)(&gspark).unwrap_err();
        assert!(err.message.contains("memra-spark"), "{err}");

        let err = (target_5090::SPEC.admits)(&g6k).unwrap_err();
        assert!(err.message.contains("memra-6k"), "{err}");

        let err = (target_6k::SPEC.admits)(&g5090).unwrap_err();
        assert!(err.message.contains("memra-5090"), "{err}");

        let err = (target_spark::SPEC.admits)(&g5090).unwrap_err();
        assert!(err.message.contains("memra-5090"), "{err}");
    }

    #[test]
    fn non_blackwell_pro6000_max_q_is_not_classified_as_blackwell_max_q() {
        let ada = DetectedGpu::from_name("NVIDIA RTX PRO 6000 Ada Generation Max-Q");
        assert!(!ada.is_rtx_pro_6000_blackwell());
        assert!(!ada.is_pro6000_max_q());
        assert_eq!(ada.recommended_package(), None);

        let bw = DetectedGpu::from_name("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition");
        assert!(bw.is_rtx_pro_6000_blackwell());
        assert!(bw.is_pro6000_max_q());
        assert_eq!(bw.recommended_package(), Some(HardwarePackageId::Rtx6k));
    }

    #[cfg(all(feature = "pkg-5090", feature = "pkg-6k", feature = "pkg-spark"))]
    #[test]
    fn matrix_renders_all_three_packages() {
        let m = render_matrix();
        assert!(m.contains("memra-5090"));
        assert!(m.contains("memra-6k"));
        assert!(m.contains("memra-spark"));
        assert!(m.contains("dflash2_selector_vt"));
        assert!(m.contains("f8f4_prefill"));
    }
}
