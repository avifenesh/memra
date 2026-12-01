//! Thin re-export of [`memra_admit::memory`].

pub(crate) use memra_admit::memory::*;

#[cfg(test)]
mod parity_tests {
    #[test]
    fn pro6000_workstation_predicate_matches_engine_hardware_target() {
        for name in [
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "NVIDIA RTX PRO 6000 Ada Generation Workstation",
            "NVIDIA GeForce RTX 5090",
            "NVIDIA GB10",
            "NVIDIA B200",
            "",
        ] {
            assert_eq!(
                memra_admit::memory::is_pro6000_workstation(name),
                memra_engine::parallel::HardwareTarget::is_pro6000_workstation(name),
                "device name mismatch for {name:?}"
            );
        }
    }
}
