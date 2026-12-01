//! `memra-spark`: DGX Spark / GB10 (`sm_121a`, aarch64) package built on top of `memra` core.
//!
//! Owns GB10 unified-memory hardware admission, tuned profile defaults (F8F4 prefill, 48-SM
//! deep attention rung, unified-memory timeouts, DSpark prefix restore) and independent
//! feature adoption. Edits inside this crate (and `memra-profile/src/target_spark.rs`) gate
//! only on `gb10` (`sm_121a`), so Spark features ship without waiting on or altering
//! `memra-5090` or `memra-6k`.

pub use memra_profile::target_spark::{ADOPTIONS, SPEC, admits, adoptions, resolve};
pub use memra_profile::{DetectedGpu, FeatureAdoption, HardwareProfile, PackageSpec, ProfileError};

/// Package version of `memra-spark` (may advance independently of `memra-5090` and `memra-6k`).
pub const PACKAGE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Required CUDA SASS build target for `memra-spark`.
pub const REQUIRED_CUDA_TARGET: &str = SPEC.required_cuda_target;

/// Run the `memra-spark` CLI and OpenAI-compatible HTTP server.
pub fn serve_main() -> Result<(), Box<dyn std::error::Error>> {
    memra_server::serve_main_for_package(&SPEC, PACKAGE_VERSION)
}

#[cfg(test)]
mod tests {
    use super::*;
    use memra_profile::{Dflash2VerifyWindowPolicy, FaDeepPolicy, HardwarePackageId};
    use memra_server::{PackageCliAction, parse_package_cli};

    #[test]
    fn spec_binds_to_spark_sm121a() {
        assert_eq!(SPEC.package, HardwarePackageId::Spark);
        assert_eq!(REQUIRED_CUDA_TARGET, "121a");
        assert_eq!(SPEC.supported_host_arch, "aarch64");
    }

    #[test]
    fn admits_gb10_and_refuses_other_hardware_packages() {
        let gb10 = DetectedGpu::from_name("NVIDIA GB10");
        assert!(admits(&gb10).is_ok());

        let profile = resolve(&gb10).unwrap();
        assert!(profile.engine.f8f4_prefill_default);
        assert_eq!(profile.engine.fa_deep_policy, FaDeepPolicy::Gb10DeepRung);
        assert_eq!(
            profile.engine.dflash2_verify_window,
            Dflash2VerifyWindowPolicy::Ladder
        );
        assert!(profile.server.dspark_restore_default);
        assert!(profile.server.unified_request_timeouts);

        let err_5090 = admits(&DetectedGpu::from_name(
            "NVIDIA GeForce RTX 5090 Laptop GPU",
        ))
        .unwrap_err();
        assert!(err_5090.message.contains("memra-5090"), "{err_5090}");

        let err_6k = admits(&DetectedGpu::from_name(
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        ))
        .unwrap_err();
        assert!(err_6k.message.contains("memra-6k"), "{err_6k}");
    }

    #[test]
    fn cli_supports_features_check_and_serve() {
        let args = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        match parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["features", "--json"])).unwrap() {
            PackageCliAction::PrintAndExit(out) => {
                let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
                assert_eq!(parsed["package"], "spark");
            }
            other => panic!("unexpected action: {other:?}"),
        }
        assert_eq!(
            parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["check"])).unwrap(),
            PackageCliAction::CheckDevice { json: false }
        );
        assert_eq!(
            parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["serve"])).unwrap(),
            PackageCliAction::Serve
        );
    }
}
