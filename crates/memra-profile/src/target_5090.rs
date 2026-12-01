//! RTX 5090 (`memra-5090`) hardware profile, admission guard and feature adoption ledger.
//!
//! Changes to this file affect only the `rtx5090` (`sm_120a`) package and device class.

use crate::{
    AdoptionStatus, DetectedGpu, DevPenaltyScope, Dflash2VerifyWindowPolicy, EngineProfile,
    FaDeepPolicy, FeatureAdoption, HandoffIoPolicy, HardwarePackageId, HardwareProfile,
    PackageSpec, PinnedHostKind, ProfileError, ServerProfile, VmmGrowPolicy,
};

pub static SPEC: PackageSpec = PackageSpec {
    package: HardwarePackageId::Rtx5090,
    required_cuda_target: "120a",
    supported_host_arch: "x86_64",
    admits,
    resolve,
    adoptions,
};

pub fn admits(gpu: &DetectedGpu) -> Result<(), ProfileError> {
    if gpu.is_rtx_5090() {
        Ok(())
    } else {
        Err(ProfileError::wrong_hardware(
            HardwarePackageId::Rtx5090,
            gpu,
        ))
    }
}

pub fn resolve(gpu: &DetectedGpu) -> Result<HardwareProfile, ProfileError> {
    admits(gpu)?;
    let laptop = gpu.is_rtx_5090_laptop();
    let variant = if laptop {
        "rtx5090-laptop"
    } else {
        "rtx5090-desktop"
    };
    Ok(HardwareProfile {
        package: HardwarePackageId::Rtx5090,
        variant,
        engine: EngineProfile {
            dflash2_verify_window: Dflash2VerifyWindowPolicy::selector_q_025(),
            f8f4_prefill_default: false,
            fa_deep_policy: FaDeepPolicy::Standard,
            pinned_host_kind: PinnedHostKind::WriteCombined,
            vmm_grow_policy: VmmGrowPolicy::Helper,
            vmm_grow_source: "rtx5090-receipt",
            moe_in_token_prefetch: laptop,
            moe_in_token_prefetch_source: if laptop {
                "rtx5090-laptop-receipt"
            } else {
                "no-receipt-default"
            },
            multi_card_distributed_qualified: false,
            max_cards: 1,
        },
        server: ServerProfile {
            kv_vmm_planes: false,
            admit_vmm_memory: false,
            admit_vmm_source: "not the receipted card",
            handoff_io: HandoffIoPolicy::Buffered,
            dspark_restore_default: false,
            park_compact: true,
            prefill_held_charge: laptop && !gpu.unified_memory,
            spec_k_cold_long_measured: laptop,
            spec_cost_fits_draft_step: false,
            batch_oom_recover: laptop,
            admit_w_release: false,
            serve_devpenalty: DevPenaltyScope::DenseQwen35,
            unified_request_timeouts: false,
        },
    })
}

pub fn adoptions() -> &'static [FeatureAdoption] {
    ADOPTIONS
}

pub const ADOPTIONS: &[FeatureAdoption] = &[
    FeatureAdoption {
        id: "dflash2_selector_vt",
        summary: "DFlash2 selector-confidence cumulative survival verify window (tau=0.25)",
        status: AdoptionStatus::Adopted {
            receipt: "research/dflash2-selector-vt-20261201/ (+10.2% vs ladder, bit-exact)",
        },
    },
    FeatureAdoption {
        id: "f8f4_prefill",
        summary: "NVFP4 W4A8 prefill F8F4 v1/v2/v3 route default",
        status: AdoptionStatus::NotApplicable {
            reason: "discrete GDDR7 5090 keeps W4A8 default; F8F4 is tuned for GB10 LPDDR5x",
        },
    },
    FeatureAdoption {
        id: "fa_deep_rung",
        summary: "48-SM deep flash-attention split-K rung past 16k tokens",
        status: AdoptionStatus::NotApplicable {
            reason: "48-SM GB10 rung only; 82/170-SM 5090 uses standard ladder",
        },
    },
    FeatureAdoption {
        id: "pinned_host_cached",
        summary: "Cached pinned host allocations for KV tier transfer",
        status: AdoptionStatus::Pending {
            reason: "research/spill-a-20260919/DAY14.md D2H clause inconclusive; keeps write-combined",
        },
    },
    FeatureAdoption {
        id: "kv_vmm_inline_grow",
        summary: "Inline VMM grow placement for on-demand KV extents",
        status: AdoptionStatus::NotApplicable {
            reason: "research/spill-b-20260919/DAY37.md 2.1 qualified helper placement on 5090",
        },
    },
    FeatureAdoption {
        id: "moe_in_token_prefetch",
        summary: "In-token MoE cache prefetch",
        status: AdoptionStatus::AdoptedVariant {
            variant: "RTX 5090 Laptop GPU",
            receipt: "research/spill-b-20260919/ rtx5090-day59/ (desktop 5090 pending)",
        },
    },
    FeatureAdoption {
        id: "multi_card_distributed",
        summary: "Multi-card TP/EP distributed execution (up to 8 cards)",
        status: AdoptionStatus::NotApplicable {
            reason: "single-card target (max_cards=1)",
        },
    },
    FeatureAdoption {
        id: "kv_vmm_planes",
        summary: "On-demand VMM K/V planes default",
        status: AdoptionStatus::Pending {
            reason: "pending RTX 5090 deciding cell; keeps pooled planes",
        },
    },
    FeatureAdoption {
        id: "admit_vmm_memory",
        summary: "Memory-shaped admission (open-output charge + host-tier reclaim)",
        status: AdoptionStatus::Pending {
            reason: "pending RTX 5090 single-card receipt",
        },
    },
    FeatureAdoption {
        id: "handoff_io_direct",
        summary: "O_DIRECT host-tier handoff export writer",
        status: AdoptionStatus::NotApplicable {
            reason: "1 GiB RTX 5090 cell read flat; keeps buffered writer",
        },
    },
    FeatureAdoption {
        id: "dspark_prefix_restore",
        summary: "DFlash/DSpark restorable prefix hit default",
        status: AdoptionStatus::NotApplicable {
            reason: "research/dflash-restorable-hit-20261103/rig5090-flip/ (24 GB cap limits concurrency)",
        },
    },
    FeatureAdoption {
        id: "kv_park_compact",
        summary: "Park-time KV continuation compaction",
        status: AdoptionStatus::Adopted {
            receipt: "docs/decisions/KV-PARK-COMPACT-DEFAULT.md",
        },
    },
    FeatureAdoption {
        id: "prefill_held_charge",
        summary: "Admission charges held prefill workspace instead of cold charge",
        status: AdoptionStatus::AdoptedVariant {
            variant: "RTX 5090 Laptop GPU",
            receipt: "research/c8-workspace-20261108/ (desktop 5090 prime graph pending)",
        },
    },
    FeatureAdoption {
        id: "spec_k_cold_long_k2",
        summary: "Cold-long MTP draft depth K=2 on 1024+ token prompts",
        status: AdoptionStatus::AdoptedVariant {
            variant: "RTX 5090 Laptop GPU",
            receipt: "research/spec-k-cold-long-20261109/ (desktop 5090 pending)",
        },
    },
    FeatureAdoption {
        id: "spec_cost_draft_step_fit",
        summary: "Boot calibration per-draft-step cost fit",
        status: AdoptionStatus::Pending {
            reason: "pending RTX 5090 calibration receipt",
        },
    },
    FeatureAdoption {
        id: "batch_oom_recover",
        summary: "Single reclaim retry on untouched batched chunk OOM",
        status: AdoptionStatus::AdoptedVariant {
            variant: "RTX 5090 Laptop GPU",
            receipt: "memra server laptop receipt (desktop 5090 pending)",
        },
    },
    FeatureAdoption {
        id: "admit_w_release",
        summary: "Prime-completion workspace release from admission books",
        status: AdoptionStatus::Pending {
            reason: "DAY45/DAY46 enforce-wrel cells not yet run on RTX 5090",
        },
    },
    FeatureAdoption {
        id: "serve_devpenalty",
        summary: "Device-side repetition/frequency/presence penalty default",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Dense Qwen35",
            receipt: "memra serve_devpenalty receipt (MoE pending)",
        },
    },
    FeatureAdoption {
        id: "unified_request_timeouts",
        summary: "Unified-memory streaming TTFT and non-stream timeout scaling",
        status: AdoptionStatus::NotApplicable {
            reason: "discrete VRAM target",
        },
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laptop_and_desktop_5090_resolve_expected_knobs() {
        let laptop = resolve(&DetectedGpu::from_name(
            "NVIDIA GeForce RTX 5090 Laptop GPU",
        ))
        .unwrap();
        assert_eq!(laptop.variant, "rtx5090-laptop");
        assert_eq!(
            laptop.engine.dflash2_verify_window,
            Dflash2VerifyWindowPolicy::selector_q_025()
        );
        assert!(laptop.engine.moe_in_token_prefetch);
        assert!(laptop.server.park_compact);
        assert!(laptop.server.prefill_held_charge);
        assert!(laptop.server.spec_k_cold_long_measured);
        assert!(laptop.server.batch_oom_recover);
        assert!(!laptop.server.dspark_restore_default);
        assert!(!laptop.server.kv_vmm_planes);

        let desktop = resolve(&DetectedGpu::from_name("NVIDIA GeForce RTX 5090")).unwrap();
        assert_eq!(desktop.variant, "rtx5090-desktop");
        assert_eq!(
            desktop.engine.dflash2_verify_window,
            Dflash2VerifyWindowPolicy::selector_q_025()
        );
        assert!(!desktop.engine.moe_in_token_prefetch);
        assert!(desktop.server.park_compact);
        assert!(!desktop.server.prefill_held_charge);
        assert!(!desktop.server.spec_k_cold_long_measured);
        assert!(!desktop.server.batch_oom_recover);
    }
}
