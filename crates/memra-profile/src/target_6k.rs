//! RTX PRO 6000 Blackwell (`memra-6k`) hardware profile, admission guard and feature adoption ledger.
//!
//! Changes to this file affect only the `rtxpro6000` (`sm_120a`) package and device class.

use crate::{
    AdoptionStatus, DetectedGpu, DevPenaltyScope, Dflash2VerifyWindowPolicy, EngineProfile,
    FaDeepPolicy, FeatureAdoption, HandoffIoPolicy, HardwarePackageId, HardwareProfile,
    PackageSpec, PinnedHostKind, ProfileError, ServerProfile, VmmGrowPolicy,
};

pub static SPEC: PackageSpec = PackageSpec {
    package: HardwarePackageId::Rtx6k,
    required_cuda_target: "120a",
    supported_host_arch: "x86_64",
    admits,
    resolve,
    adoptions,
};

pub fn admits(gpu: &DetectedGpu) -> Result<(), ProfileError> {
    if gpu.is_rtx_pro_6000_blackwell() {
        Ok(())
    } else {
        Err(ProfileError::wrong_hardware(HardwarePackageId::Rtx6k, gpu))
    }
}

pub fn resolve(gpu: &DetectedGpu) -> Result<HardwareProfile, ProfileError> {
    admits(gpu)?;
    let workstation = gpu.is_pro6000_workstation();
    let max_q = gpu.is_pro6000_max_q();
    let variant = if workstation {
        "rtx-pro-6000-workstation"
    } else if max_q {
        "rtx-pro-6000-max-q"
    } else {
        "rtx-pro-6000-server"
    };
    let (admit_vmm_memory, admit_vmm_source) = if !workstation {
        (false, "not the receipted card")
    } else if gpu.multi_device {
        (false, "multi-device deployment: the receipt is one card")
    } else {
        (true, "pro6000-ws-receipt")
    };
    Ok(HardwareProfile {
        package: HardwarePackageId::Rtx6k,
        variant,
        engine: EngineProfile {
            dflash2_verify_window: Dflash2VerifyWindowPolicy::Ladder,
            f8f4_prefill_default: false,
            fa_deep_policy: FaDeepPolicy::Standard,
            pinned_host_kind: PinnedHostKind::Cached,
            vmm_grow_policy: if workstation {
                VmmGrowPolicy::Inline
            } else {
                VmmGrowPolicy::Helper
            },
            vmm_grow_source: if workstation {
                "pro6000-ws-receipt"
            } else {
                "no-receipt-default"
            },
            moe_in_token_prefetch: workstation,
            moe_in_token_prefetch_source: if workstation {
                "pro6000-ws-receipt"
            } else {
                "no-receipt-default"
            },
            multi_card_distributed_qualified: true,
            max_cards: 8,
        },
        server: ServerProfile {
            kv_vmm_planes: workstation,
            admit_vmm_memory,
            admit_vmm_source,
            handoff_io: if workstation {
                HandoffIoPolicy::Direct
            } else {
                HandoffIoPolicy::Buffered
            },
            dspark_restore_default: max_q,
            park_compact: workstation,
            prefill_held_charge: false,
            spec_k_cold_long_measured: max_q,
            spec_cost_fits_draft_step: max_q,
            batch_oom_recover: workstation,
            admit_w_release: workstation,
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
        status: AdoptionStatus::Pending {
            reason: "adopted in memra-5090; pending RTX PRO 6000 Blackwell A/B",
        },
    },
    FeatureAdoption {
        id: "f8f4_prefill",
        summary: "NVFP4 W4A8 prefill F8F4 v1/v2/v3 route default",
        status: AdoptionStatus::NotApplicable {
            reason: "discrete GDDR7 PRO 6000 keeps W4A8 default; F8F4 is tuned for GB10 LPDDR5x",
        },
    },
    FeatureAdoption {
        id: "fa_deep_rung",
        summary: "48-SM deep flash-attention split-K rung past 16k tokens",
        status: AdoptionStatus::NotApplicable {
            reason: "48-SM GB10 rung only; 188-SM PRO 6000 uses standard ladder",
        },
    },
    FeatureAdoption {
        id: "pinned_host_cached",
        summary: "Cached pinned host allocations for KV tier transfer",
        status: AdoptionStatus::Adopted {
            receipt: "research/spill-a-20260919/DAY13.md pro-single-day13/pinned-ab-160m-s2",
        },
    },
    FeatureAdoption {
        id: "kv_vmm_inline_grow",
        summary: "Inline VMM grow placement for on-demand KV extents",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Workstation Edition (600 W)",
            receipt: "research/spill-b-20260919/DAY37.md 2.5 (Max-Q/Server keep helper)",
        },
    },
    FeatureAdoption {
        id: "moe_in_token_prefetch",
        summary: "In-token MoE cache prefetch",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Workstation Edition (600 W)",
            receipt: "research/spill-b-20260919/ pro-single-day61/ (Max-Q/Server pending)",
        },
    },
    FeatureAdoption {
        id: "multi_card_distributed",
        summary: "Multi-card TP/EP distributed execution (up to 8 cards)",
        status: AdoptionStatus::Adopted {
            receipt: "Step-3.7 / DeepSeek-V4.1 multi-card qualification on RTX PRO 6000 Blackwell",
        },
    },
    FeatureAdoption {
        id: "kv_vmm_planes",
        summary: "On-demand VMM K/V planes default",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Workstation Edition (600 W)",
            receipt: "docs/decisions/KV-VMM-SERVING-DEFAULT.md (Max-Q/Server pending)",
        },
    },
    FeatureAdoption {
        id: "admit_vmm_memory",
        summary: "Memory-shaped admission (open-output charge + host-tier reclaim)",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Workstation Edition single-card",
            receipt: "research/spill-b-20260919/ single-card receipt",
        },
    },
    FeatureAdoption {
        id: "handoff_io_direct",
        summary: "O_DIRECT host-tier handoff export writer",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Workstation Edition (600 W)",
            receipt: "docs/decisions/HANDOFF-DIRECT-EXPORT.md (8.3-8.4% faster export)",
        },
    },
    FeatureAdoption {
        id: "dspark_prefix_restore",
        summary: "DFlash/DSpark restorable prefix hit default",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Max-Q Workstation Edition",
            receipt: "memra#1031 cold-drafter gate (Workstation/Server pending)",
        },
    },
    FeatureAdoption {
        id: "kv_park_compact",
        summary: "Park-time KV continuation compaction",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Workstation Edition (600 W)",
            receipt: "docs/decisions/KV-PARK-COMPACT-DEFAULT.md (Max-Q/Server pending)",
        },
    },
    FeatureAdoption {
        id: "prefill_held_charge",
        summary: "Admission charges held prefill workspace instead of cold charge",
        status: AdoptionStatus::Pending {
            reason: "adopted on RTX 5090 Laptop; pending RTX PRO 6000 measurement",
        },
    },
    FeatureAdoption {
        id: "spec_k_cold_long_k2",
        summary: "Cold-long MTP draft depth K=2 on 1024+ token prompts",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Max-Q Workstation Edition",
            receipt: "research/spec-k-cold-long-20261109/ (Workstation/Server pending)",
        },
    },
    FeatureAdoption {
        id: "spec_cost_draft_step_fit",
        summary: "Boot calibration per-draft-step cost fit",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Max-Q Workstation Edition",
            receipt: "research/spec-cost-draft-step-20261109/ (Workstation/Server pending)",
        },
    },
    FeatureAdoption {
        id: "batch_oom_recover",
        summary: "Single reclaim retry on untouched batched chunk OOM",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Workstation Edition (600 W)",
            receipt: "memra server Workstation receipt (Max-Q/Server pending)",
        },
    },
    FeatureAdoption {
        id: "admit_w_release",
        summary: "Prime-completion workspace release from admission books",
        status: AdoptionStatus::AdoptedVariant {
            variant: "Workstation Edition (600 W)",
            receipt: "docs/decisions/ADMIT-W-RELEASE-DEFAULT.md (Max-Q/Server pending)",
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
            reason: "discrete 96 GB VRAM target",
        },
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workstation_max_q_and_server_editions_resolve_distinct_knobs() {
        let ws = resolve(&DetectedGpu::from_name(
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        ))
        .unwrap();
        assert_eq!(ws.variant, "rtx-pro-6000-workstation");
        assert_eq!(ws.engine.pinned_host_kind, PinnedHostKind::Cached);
        assert_eq!(ws.engine.vmm_grow_policy, VmmGrowPolicy::Inline);
        assert!(ws.engine.moe_in_token_prefetch);
        assert!(ws.engine.multi_card_distributed_qualified);
        assert!(ws.server.kv_vmm_planes);
        assert!(ws.server.admit_vmm_memory);
        assert_eq!(ws.server.handoff_io, HandoffIoPolicy::Direct);
        assert!(ws.server.park_compact);
        assert!(ws.server.batch_oom_recover);
        assert!(ws.server.admit_w_release);
        assert!(!ws.server.dspark_restore_default);

        let ws_multi = resolve(
            &DetectedGpu::from_name("NVIDIA RTX PRO 6000 Blackwell Workstation Edition")
                .with_multi_device(true),
        )
        .unwrap();
        assert!(!ws_multi.server.admit_vmm_memory);

        let maxq = resolve(&DetectedGpu::from_name(
            "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        ))
        .unwrap();
        assert_eq!(maxq.variant, "rtx-pro-6000-max-q");
        assert_eq!(maxq.engine.pinned_host_kind, PinnedHostKind::Cached);
        assert_eq!(maxq.engine.vmm_grow_policy, VmmGrowPolicy::Helper);
        assert!(!maxq.server.kv_vmm_planes);
        assert!(maxq.server.dspark_restore_default);
        assert!(maxq.server.spec_k_cold_long_measured);
        assert!(maxq.server.spec_cost_fits_draft_step);

        let srv = resolve(&DetectedGpu::from_name(
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        ))
        .unwrap();
        assert_eq!(srv.variant, "rtx-pro-6000-server");
        assert_eq!(srv.engine.pinned_host_kind, PinnedHostKind::Cached);
        assert!(!srv.server.dspark_restore_default);
        assert!(!srv.server.spec_k_cold_long_measured);
    }
}
