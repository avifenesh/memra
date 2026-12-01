//! `memra-6k`: RTX PRO 6000 Blackwell (`sm_120a`, x86_64) package built on top of `memra` core.
//!
//! Owns RTX PRO 6000 Blackwell (Workstation, Max-Q Workstation, Server Edition and multi-card
//! TP/EP) hardware admission, tuned profile defaults and independent feature adoption. Edits
//! inside this crate (and `memra-profile/src/target_6k.rs`) gate only on `rtxpro6000`
//! (`sm_120a`), so new 6k capabilities ship without waiting on or altering `memra-5090` or
//! `memra-spark`.

pub use memra_profile::target_6k::{ADOPTIONS, SPEC, admits, adoptions, resolve};
pub use memra_profile::{DetectedGpu, FeatureAdoption, HardwareProfile, PackageSpec, ProfileError};

/// Package version of `memra-6k` (may advance independently of `memra-5090` and `memra-spark`).
pub const PACKAGE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Required CUDA SASS build target for `memra-6k`.
pub const REQUIRED_CUDA_TARGET: &str = SPEC.required_cuda_target;

/// Run the `memra-6k` CLI and OpenAI-compatible HTTP server.
pub fn serve_main() -> Result<(), Box<dyn std::error::Error>> {
    memra_server::serve_main_for_package(&SPEC, PACKAGE_VERSION)
}

#[cfg(test)]
mod tests {
    use super::*;
    use memra_profile::{Dflash2VerifyWindowPolicy, HardwarePackageId, PinnedHostKind};
    use memra_server::{PackageCliAction, parse_package_cli};

    #[test]
    fn spec_binds_to_rtx6k_sm120a() {
        assert_eq!(SPEC.package, HardwarePackageId::Rtx6k);
        assert_eq!(REQUIRED_CUDA_TARGET, "120a");
        assert_eq!(SPEC.supported_host_arch, "x86_64");
    }

    #[test]
    fn admits_pro6000_editions_and_refuses_other_hardware_packages() {
        let ws = DetectedGpu::from_name("NVIDIA RTX PRO 6000 Blackwell Workstation Edition");
        let maxq =
            DetectedGpu::from_name("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition");
        let srv = DetectedGpu::from_name("NVIDIA RTX PRO 6000 Blackwell Server Edition");
        assert!(admits(&ws).is_ok());
        assert!(admits(&maxq).is_ok());
        assert!(admits(&srv).is_ok());

        let profile = resolve(&ws).unwrap();
        assert_eq!(profile.engine.pinned_host_kind, PinnedHostKind::Cached);
        assert_eq!(
            profile.engine.dflash2_verify_window,
            Dflash2VerifyWindowPolicy::Ladder
        );
        assert!(profile.server.kv_vmm_planes);

        let err_5090 = admits(&DetectedGpu::from_name(
            "NVIDIA GeForce RTX 5090 Laptop GPU",
        ))
        .unwrap_err();
        assert!(err_5090.message.contains("memra-5090"), "{err_5090}");

        let err_spark = admits(&DetectedGpu::from_name("NVIDIA GB10")).unwrap_err();
        assert!(err_spark.message.contains("memra-spark"), "{err_spark}");
    }

    #[test]
    fn cli_supports_features_check_and_serve() {
        let args = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        match parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["features", "--json"])).unwrap() {
            PackageCliAction::PrintAndExit(out) => {
                let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
                assert_eq!(parsed["package"], "rtx6k");
            }
            other => panic!("unexpected action: {other:?}"),
        }
        assert_eq!(
            parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["check", "--json"])).unwrap(),
            PackageCliAction::CheckDevice { json: true }
        );
        assert_eq!(
            parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&[])).unwrap(),
            PackageCliAction::Serve
        );
    }
}
