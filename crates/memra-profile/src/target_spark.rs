//! DGX Spark / GB10 (`memra-spark`) hardware profile, admission guard and feature adoption ledger.
//!
//! Changes to this file affect only the `gb10` (`sm_121a`) package and device class.

use crate::{
    AdoptionStatus, DetectedGpu, DevPenaltyScope, Dflash2VerifyWindowPolicy, EngineProfile,
    FaDeepPolicy, FeatureAdoption, HandoffIoPolicy, HardwarePackageId, HardwareProfile,
    PackageSpec, PinnedHostKind, ProfileError, ServerProfile, VmmGrowPolicy,
};

pub static SPEC: PackageSpec = PackageSpec {
    package: HardwarePackageId::Spark,
    required_cuda_target: "121a",
    supported_host_arch: "aarch64",
    admits,
    resolve,
    adoptions,
};

pub fn admits(gpu: &DetectedGpu) -> Result<(), ProfileError> {
    if gpu.is_gb10() {
        Ok(())
    } else {
        Err(ProfileError::wrong_hardware(HardwarePackageId::Spark, gpu))
    }
}

pub fn resolve(gpu: &DetectedGpu) -> Result<HardwareProfile, ProfileError> {
    admits(gpu)?;
    Ok(HardwareProfile {
        package: HardwarePackageId::Spark,
        variant: "dgx-spark-gb10",
        engine: EngineProfile {
            dflash2_verify_window: Dflash2VerifyWindowPolicy::Ladder,
            f8f4_prefill_default: gpu.unified_memory,
            fa_deep_policy: if gpu.sm_count == 48 && gpu.unified_memory {
                FaDeepPolicy::Gb10DeepRung
            } else {
                FaDeepPolicy::Standard
            },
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
            dspark_restore_default: true,
            park_compact: false,
            prefill_held_charge: false,
            spec_k_cold_long_measured: false,
            spec_cost_fits_draft_step: false,
            batch_oom_recover: false,
            admit_w_release: false,
            serve_devpenalty: DevPenaltyScope::DenseAndMoeQwen35,
            unified_request_timeouts: gpu.unified_memory,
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
        status: AdoptionStatus::Pending {
            reason: "adopted in memra-5090; pending GB10 A/B",
        },
    },
    FeatureAdoption {
        id: "f8f4_prefill",
        summary: "NVFP4 W4A8 prefill F8F4 v1/v2/v3 route default",
        status: AdoptionStatus::Adopted {
            receipt: "research/gb10-prefill-20261106/ (+15.4% prefill on GB10 unified memory)",
        },
    },
    FeatureAdoption {
        id: "fa_deep_rung",
        summary: "48-SM deep flash-attention split-K rung past 16k tokens",
        status: AdoptionStatus::Adopted {
            receipt: "GB10 48-SM deep ladder rung",
        },
    },
    FeatureAdoption {
        id: "pinned_host_cached",
        summary: "Cached pinned host allocations for KV tier transfer",
        status: AdoptionStatus::Pending {
            reason: "no GB10 receipt yet; keeps write-combined",
        },
    },
    FeatureAdoption {
        id: "kv_vmm_inline_grow",
        summary: "Inline VMM grow placement for on-demand KV extents",
        status: AdoptionStatus::Pending {
            reason: "no GB10 VMM stage-0 receipt; keeps helper",
        },
    },
    FeatureAdoption {
        id: "moe_in_token_prefetch",
        summary: "In-token MoE cache prefetch",
        status: AdoptionStatus::Pending {
            reason: "no GB10 receipt yet",
        },
    },
    FeatureAdoption {
        id: "multi_card_distributed",
        summary: "Multi-card TP/EP distributed execution (up to 8 cards)",
        status: AdoptionStatus::NotApplicable {
            reason: "single-SoC unified memory node (max_cards=1)",
        },
    },
    FeatureAdoption {
        id: "kv_vmm_planes",
        summary: "On-demand VMM K/V planes default",
        status: AdoptionStatus::Pending {
            reason: "no GB10 VMM serving cell; keeps pooled planes",
        },
    },
    FeatureAdoption {
        id: "admit_vmm_memory",
        summary: "Memory-shaped admission (open-output charge + host-tier reclaim)",
        status: AdoptionStatus::Pending {
            reason: "no GB10 memory-admit receipt",
        },
    },
    FeatureAdoption {
        id: "handoff_io_direct",
        summary: "O_DIRECT host-tier handoff export writer",
        status: AdoptionStatus::Pending {
            reason: "no GB10 direct handoff receipt; keeps buffered writer",
        },
    },
    FeatureAdoption {
        id: "dspark_prefix_restore",
        summary: "DFlash/DSpark restorable prefix hit default",
        status: AdoptionStatus::Adopted {
            receipt: "GB10 128 GB unified memory restore default",
        },
    },
    FeatureAdoption {
        id: "kv_park_compact",
        summary: "Park-time KV continuation compaction",
        status: AdoptionStatus::Pending {
            reason: "no GB10 park-compact receipt",
        },
    },
    FeatureAdoption {
        id: "prefill_held_charge",
        summary: "Admission charges held prefill workspace instead of cold charge",
        status: AdoptionStatus::Pending {
            reason: "unified memory keeps cold charge until GB10 measurement",
        },
    },
    FeatureAdoption {
        id: "spec_k_cold_long_k2",
        summary: "Cold-long MTP draft depth K=2 on 1024+ token prompts",
        status: AdoptionStatus::NotApplicable {
            reason: "research/gb10-decode-20261109/kcl-unit1/ measured K=3 ahead of K=2 on GB10",
        },
    },
    FeatureAdoption {
        id: "spec_cost_draft_step_fit",
        summary: "Boot calibration per-draft-step cost fit",
        status: AdoptionStatus::NotApplicable {
            reason: "research/gb10-decode-20261109/kcl-unit1/ keeps K=3 pricing on GB10",
        },
    },
    FeatureAdoption {
        id: "batch_oom_recover",
        summary: "Single reclaim retry on untouched batched chunk OOM",
        status: AdoptionStatus::Pending {
            reason: "no GB10 batch-OOM recovery receipt",
        },
    },
    FeatureAdoption {
        id: "admit_w_release",
        summary: "Prime-completion workspace release from admission books",
        status: AdoptionStatus::Pending {
            reason: "no GB10 workspace-release receipt",
        },
    },
    FeatureAdoption {
        id: "serve_devpenalty",
        summary: "Device-side repetition/frequency/presence penalty default",
        status: AdoptionStatus::Adopted {
            receipt: "docs/decisions/GB10-DEVICE-PENALTY-DEFAULT.md (dense + MoE Qwen35)",
        },
    },
    FeatureAdoption {
        id: "unified_request_timeouts",
        summary: "Unified-memory streaming TTFT and non-stream timeout scaling",
        status: AdoptionStatus::Adopted {
            receipt: "GB10 unified-memory streaming timeout policy",
        },
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gb10_resolves_unified_defaults_and_leaves_dflash2_selector_vt_pending() {
        let spark = resolve(&DetectedGpu::from_name("NVIDIA GB10")).unwrap();
        assert_eq!(spark.variant, "dgx-spark-gb10");
        assert_eq!(
            spark.engine.dflash2_verify_window,
            Dflash2VerifyWindowPolicy::Ladder
        );
        assert!(spark.engine.f8f4_prefill_default);
        assert_eq!(spark.engine.fa_deep_policy, FaDeepPolicy::Gb10DeepRung);
        assert!(spark.server.dspark_restore_default);
        assert_eq!(
            spark.server.serve_devpenalty,
            DevPenaltyScope::DenseAndMoeQwen35
        );
        assert!(spark.server.unified_request_timeouts);
        assert!(!spark.server.kv_vmm_planes);
        assert!(!spark.server.spec_k_cold_long_measured);

        let non_unified =
            resolve(&DetectedGpu::from_name("NVIDIA GB10").with_unified_memory(false)).unwrap();
        assert!(!non_unified.engine.f8f4_prefill_default);
        assert!(!non_unified.server.unified_request_timeouts);
    }
}
