//! Optional exact CPU projection of the C8 BF16 router. Selection and normalization stay on CUDA.
use super::Dev;
use cudarc::driver::{CudaSlice, PinnedHostSlice};
use std::cell::{OnceCell, RefCell};
use std::mem::size_of_val;
use std::time::Instant;

const ROWS: usize = 8;
const WIDTH: usize = 4608;
const COLUMNS: usize = 384;

#[cfg(all(
    feature = "inkling-host-experts",
    target_arch = "x86_64",
    target_os = "linux"
))]
unsafe extern "C" {
    fn memra_ink2_host_router8(weights: *const u16, x: *const f32, y: *mut f32, threads: i32);
}

#[cfg(test)]
mod tests {
    use super::{COLUMNS, Matrix, WIDTH};

    #[test]
    fn packs_bf16_in_input_major_groups_of_eight_columns_once() {
        let word = |col: usize, k: usize| ((col * 233 + k * 41) & 0xffff) as u16;
        let raw: Vec<u8> = (0..COLUMNS)
            .flat_map(|c| (0..WIDTH).flat_map(move |k| word(c, k).to_le_bytes()))
            .collect();
        let matrix = Matrix::new(Some(&raw));
        assert!(matrix.supported());
        let packed = matrix.panels().unwrap();
        for col in 0..COLUMNS {
            for k in 0..WIDTH {
                assert_eq!(
                    packed[(col / 8) * 8 * WIDTH + k * 8 + col % 8],
                    word(col, k)
                );
            }
        }
        assert_eq!(packed.as_ptr(), matrix.panels().unwrap().as_ptr());
        assert!(Matrix::new(Some(&raw[..256])).panels().is_err());
    }
}

pub(super) fn available() -> bool {
    #[cfg(all(
        feature = "inkling-host-experts",
        target_arch = "x86_64",
        target_os = "linux"
    ))]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(
        feature = "inkling-host-experts",
        target_arch = "x86_64",
        target_os = "linux"
    )))]
    {
        false
    }
}

pub(super) struct Matrix<'a> {
    raw: Option<&'a [u8]>,
    panels: OnceCell<Vec<u16>>,
}

impl<'a> Matrix<'a> {
    pub(super) fn new(raw: Option<&'a [u8]>) -> Self {
        Self {
            raw,
            panels: OnceCell::new(),
        }
    }
    pub(super) fn supported(&self) -> bool {
        self.raw.is_some_and(|raw| raw.len() == WIDTH * COLUMNS * 2)
    }
    fn panels(&self) -> Result<&[u16], String> {
        let raw = self
            .raw
            .filter(|v| v.len() == WIDTH * COLUMNS * 2)
            .ok_or("missing BF16 C8 router weights")?;
        Ok(self.panels.get_or_init(|| {
            let mut bank = Vec::with_capacity(WIDTH * COLUMNS);
            for col in (0..COLUMNS).step_by(8) {
                for k in 0..WIDTH {
                    for lane in 0..8 {
                        let off = 2 * ((col + lane) * WIDTH + k);
                        bank.push(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    }
                }
            }
            bank
        }))
    }
}

struct Buffers {
    input: PinnedHostSlice<f32>,
    cached_input: Vec<f32>,
    output: PinnedHostSlice<f32>,
}

#[derive(Default)]
pub(super) struct Runtime(RefCell<Option<Buffers>>);

#[derive(Clone, Copy, Default)]
pub struct HostRouterCounters {
    pub layers: u64,
    pub packed_bytes: u64,
    pub pack_ns: u64,
    pub readback_ns: u64,
    pub compute_ns: u64,
    pub upload_submit_ns: u64,
}

impl Runtime {
    pub(super) fn project(
        &self,
        dev: &Dev,
        matrix: &Matrix,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
        threads: usize,
    ) -> Result<(), String> {
        if !available() || !(1..=24).contains(&threads) {
            return Err("CPU router requires AVX2, FMA and 1..24 host threads".into());
        }
        let mut buffers = self.0.borrow_mut();
        if buffers.is_none() {
            let alloc = |count| -> Result<PinnedHostSlice<f32>, String> {
                // Establish valid f32 values before using cudarc's typed pinned slice API.
                let mut memory = unsafe { dev.st.context().alloc_pinned::<f32>(count) }
                    .map_err(|e| format!("CPU router buffer: {e:?}"))?;
                unsafe {
                    memory
                        .as_mut_ptr()
                        .map_err(|e| format!("CPU router buffer initialization: {e:?}"))?
                        .write_bytes(0, count);
                }
                Ok(memory)
            };
            *buffers = Some(Buffers {
                input: alloc(ROWS * WIDTH)?,
                cached_input: vec![0.; ROWS * WIDTH],
                output: alloc(ROWS * COLUMNS)?,
            });
        }
        let Buffers {
            input: staging,
            cached_input,
            output: logits,
        } = buffers.as_mut().unwrap();
        let mut counts = dev.host_router_counters.get();
        let first = matrix.panels.get().is_none();
        let begin = Instant::now();
        let weights = matrix.panels()?;
        if first {
            counts.pack_ns += begin.elapsed().as_nanos() as u64;
            counts.packed_bytes += size_of_val(weights) as u64;
        }
        let read = Instant::now();
        let source = input
            .try_slice(..ROWS * WIDTH)
            .ok_or("invalid CPU router input")?;
        dev.st
            .memcpy_dtoh(&source, staging)
            .map_err(|e| format!("CPU router readback: {e:?}"))?;
        cached_input.copy_from_slice(
            staging
                .as_slice()
                .map_err(|e| format!("CPU router input event: {e:?}"))?,
        );
        let cpu = Instant::now();
        counts.readback_ns += (cpu - read).as_nanos() as u64;
        let dst = logits
            .as_mut_ptr()
            .map_err(|e| format!("CPU router upload event: {e:?}"))?;
        #[cfg(all(
            feature = "inkling-host-experts",
            target_arch = "x86_64",
            target_os = "linux"
        ))]
        unsafe {
            memra_ink2_host_router8(weights.as_ptr(), cached_input.as_ptr(), dst, threads as i32);
        }
        #[cfg(not(all(
            feature = "inkling-host-experts",
            target_arch = "x86_64",
            target_os = "linux"
        )))]
        let _ = dst;
        let upload = Instant::now();
        counts.compute_ns += (upload - cpu).as_nanos() as u64;
        let mut target = output
            .try_slice_mut(..ROWS * COLUMNS)
            .ok_or("invalid CPU router logits")?;
        dev.st
            .memcpy_htod(logits, &mut target)
            .map_err(|e| format!("CPU router logits upload: {e:?}"))?;
        counts.upload_submit_ns += upload.elapsed().as_nanos() as u64;
        counts.layers += 1;
        dev.host_router_counters.set(counts);
        Ok(())
    }
}
