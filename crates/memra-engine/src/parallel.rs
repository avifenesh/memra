//! CUDA device-probe adapter over [`memra_parallel::parallel`].

use memra_gguf::config::ModelConfig;
use memra_gguf::model_plan::ModelPlan;
use memra_gguf::source::TensorSource;

pub use memra_parallel::parallel::*;

fn device_capacity_bytes(devices: &[usize]) -> Result<Vec<u64>, TopologyError> {
    cudarc::driver::result::init().map_err(|error| {
        TopologyError::new(format!("CUDA driver initialization failed: {error}"))
    })?;
    devices
        .iter()
        .map(|&ordinal| {
            let device = cudarc::driver::result::device::get(ordinal as i32).map_err(|error| {
                TopologyError::new(format!("CUDA device {ordinal} lookup failed: {error}"))
            })?;
            // SAFETY: `device` was returned by CUDA for this exact process-local ordinal.
            let bytes =
                unsafe { cudarc::driver::result::device::total_mem(device) }.map_err(|error| {
                    TopologyError::new(format!(
                        "CUDA device {ordinal} memory query failed: {error}"
                    ))
                })?;
            u64::try_from(bytes).map_err(|_| {
                TopologyError::new(format!("CUDA device {ordinal} memory exceeds u64"))
            })
        })
        .collect()
}

pub(crate) fn detect_uniform_hardware(devices: &[usize]) -> Result<HardwareTarget, TopologyError> {
    cudarc::driver::result::init().map_err(|error| {
        TopologyError::new(format!("CUDA driver initialization failed: {error}"))
    })?;
    let mut named = Vec::with_capacity(devices.len());
    for &ordinal in devices {
        let device = cudarc::driver::result::device::get(ordinal as i32).map_err(|error| {
            TopologyError::new(format!("CUDA device {ordinal} lookup failed: {error}"))
        })?;
        let name = cudarc::driver::result::device::get_name(device).map_err(|error| {
            TopologyError::new(format!("CUDA device {ordinal} name lookup failed: {error}"))
        })?;
        named.push((ordinal, name));
    }
    resolve_uniform_hardware(
        named
            .iter()
            .map(|(ordinal, name)| (*ordinal, name.as_str())),
    )
}

pub(crate) fn plan_auto_parallel(
    src: &dyn TensorSource,
    cfg: &ModelConfig,
    plan: &ModelPlan,
    devices: &[usize],
) -> Result<AutoParallelPlacement, TopologyError> {
    let hardware = detect_uniform_hardware(devices)?;
    let capacity_bytes = device_capacity_bytes(devices)?;
    plan_auto_parallel_with_capacities(src, cfg, plan, hardware, devices, &capacity_bytes)
}
