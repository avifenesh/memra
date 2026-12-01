//! `memra-5090`: RTX 5090 (`sm_120a`, x86_64) package built on top of `memra` core.
//!
//! Owns RTX 5090 (Desktop and Laptop) hardware admission, tuned profile defaults and
//! independent feature adoption. Edits inside this crate (and `memra-profile/src/target_5090.rs`)
//! gate only on `rtx5090` (`sm_120a`), so new 5090 capabilities ship without waiting on or
//! altering `memra-6k` or `memra-spark`.

pub use memra_profile::target_5090::{ADOPTIONS, SPEC, admits, adoptions, resolve};
pub use memra_profile::{DetectedGpu, FeatureAdoption, HardwareProfile, PackageSpec, ProfileError};

/// Package version of `memra-5090` (may advance independently of `memra-6k` and `memra-spark`).
pub const PACKAGE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Required CUDA SASS build target for `memra-5090`.
pub const REQUIRED_CUDA_TARGET: &str = SPEC.required_cuda_target;

/// Run the `memra-5090` CLI and OpenAI-compatible HTTP server.
pub fn serve_main() -> Result<(), Box<dyn std::error::Error>> {
    memra_server::serve_main_for_package(&SPEC, PACKAGE_VERSION)
}

#[cfg(test)]
mod tests {
    use super::*;
    use memra_profile::{Dflash2VerifyWindowPolicy, HardwarePackageId};
    use memra_server::{PackageCliAction, parse_package_cli};

    #[test]
    fn spec_binds_to_rtx5090_sm120a() {
        assert_eq!(SPEC.package, HardwarePackageId::Rtx5090);
        assert_eq!(REQUIRED_CUDA_TARGET, "120a");
        assert_eq!(SPEC.supported_host_arch, "x86_64");
    }

    #[test]
    fn admits_rtx5090_and_refuses_other_hardware_packages() {
        let laptop = DetectedGpu::from_name("NVIDIA GeForce RTX 5090 Laptop GPU");
        let desktop = DetectedGpu::from_name("NVIDIA GeForce RTX 5090");
        assert!(admits(&laptop).is_ok());
        assert!(admits(&desktop).is_ok());

        let profile = resolve(&laptop).unwrap();
        assert_eq!(
            profile.engine.dflash2_verify_window,
            Dflash2VerifyWindowPolicy::selector_q_025()
        );

        let err_6k = admits(&DetectedGpu::from_name(
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        ))
        .unwrap_err();
        assert!(err_6k.message.contains("memra-6k"), "{err_6k}");

        let err_spark = admits(&DetectedGpu::from_name("NVIDIA GB10")).unwrap_err();
        assert!(err_spark.message.contains("memra-spark"), "{err_spark}");
    }

    #[test]
    fn cli_supports_features_check_version_and_serve() {
        let args = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        match parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["features"])).unwrap() {
            PackageCliAction::PrintAndExit(out) => {
                assert!(out.contains("memra-5090"));
                assert!(out.contains("dflash2_selector_vt"));
                assert!(out.contains("ADOPTED"));
            }
            other => panic!("unexpected action: {other:?}"),
        }
        match parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["features", "--json"])).unwrap() {
            PackageCliAction::PrintAndExit(out) => {
                let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
                assert_eq!(parsed["package"], "rtx5090");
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
        match parse_package_cli(&SPEC, "0.999.0", &args(&["serve", "--version"])).unwrap() {
            PackageCliAction::PrintAndExit(out) => {
                assert!(out.starts_with("memra-5090 0.999.0 "), "{out}");
            }
            other => panic!("unexpected action: {other:?}"),
        }
        assert_eq!(
            parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["--gen-key", "acme"])).unwrap(),
            PackageCliAction::KeyCli(args(&["--gen-key", "acme"]))
        );
        assert!(
            parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["--help", "--bogus"]))
                .unwrap_err()
                .contains("memra-5090 --help")
        );
        assert!(
            parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["matrix", "--json"]))
                .unwrap_err()
                .contains("memra-5090 matrix")
        );
        assert!(
            parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["--version", "--version"]))
                .unwrap_err()
                .contains("memra-5090 --version")
        );
        assert!(parse_package_cli(&SPEC, PACKAGE_VERSION, &args(&["--unknown"])).is_err());
    }
}
