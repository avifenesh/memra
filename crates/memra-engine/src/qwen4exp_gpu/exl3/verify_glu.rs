//! Exact multirow EXL3 bank probe. The ID and rewind gates run on one host
//! thread. A null counter means the original chain was requested.
use super::*;
use std::cell::Cell;

thread_local! {
    static COUNT: Cell<Option<usize>> = const { Cell::new(None) };
}

pub fn arm(active: bool) -> Res<()> {
    if active && !cfg!(memra_ada_mma) {
        return Err("EXL3 verification probe requires SM89".into());
    }
    COUNT.set(active.then_some(0));
    Ok(())
}

pub fn dispatches() -> Option<usize> {
    COUNT.get()
}

pub(super) fn eligible(rates: [i32; 3], t: usize, selected: usize, h: usize, ff: usize) -> bool {
    cfg!(memra_ada_mma)
        && dispatches().is_some()
        && (2..=9).contains(&t)
        && (selected, h, ff) == (8, 2048, 512)
        && matches!(rates, [7, 7, 8 | 10] | [8, 8, 10] | [10, 10, 10])
}

#[cfg(memra_ada_mma)]
unsafe extern "C" {
    fn memra_exl3_verify_glu(
        planes: u64,
        ids: u64,
        pairs: i32,
        gu: i32,
        down: i32,
        input: u64,
        gate: u64,
        work: u64,
        rows: u64,
        stream: *mut c_void,
    ) -> i32;
}

#[cfg_attr(not(memra_ada_mma), allow(unused_variables))]
pub(super) fn launch(
    e: &Engine,
    bank: &Bank,
    ids: &CudaSlice<i32>,
    input: &CudaSlice<f32>,
    gate: &mut CudaSlice<f32>,
    work: &mut CudaSlice<f32>,
    rows: &mut CudaSlice<f32>,
    pairs: usize,
) -> Res<()> {
    #[cfg(not(memra_ada_mma))]
    return Err("EXL3 verification probe unavailable".into());
    #[cfg(memra_ada_mma)]
    {
        let s = e.gpu.stream();
        let err = unsafe {
            memra_exl3_verify_glu(
                bank.planes.device_ptr(&s).0,
                ids.device_ptr(&s).0,
                pairs as i32,
                bank.rates[0],
                bank.rates[2],
                input.device_ptr(&s).0,
                gate.device_ptr_mut(&s).0,
                work.device_ptr_mut(&s).0,
                rows.device_ptr_mut(&s).0,
                s.cu_stream() as *mut c_void,
            )
        };
        if err != 0 {
            return Err(format!("EXL3 verification CUDA error {err}").into());
        }
        COUNT.set(dispatches().map(|n| n + 1));
        Ok(())
    }
}

/// Exercise independent signed projection scales, nonmonotone top-8 routes,
/// repeated IDs across rows and every gate/up/down rate on the two targets.
/// Time the whole bank including the unchanged final weighted reduction.
pub fn gate(e: &Engine) -> Res<()> {
    use cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
    const H: usize = 2048;
    const F: usize = 512;
    const E: usize = 64;
    const REPS: usize = 128;
    arm(true)?;
    if !step_ws_on() || eligible([7, 8, 10], 2, 8, H, F) || eligible([7, 7, 8], 1, 8, H, F) {
        return Err("invalid verification dispatch boundary or workspace disabled".into());
    }
    let stream = e.stream();
    let mut seed = 0x8af1_3659u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for rates in [[7, 7, 8], [7, 7, 10], [8, 8, 10], [10, 10, 10]] {
        let mut desc = vec![0u64; E * 12];
        let mut slabs = Vec::new();
        for (part, &rate) in rates.iter().enumerate() {
            let bytes = H * F / 16 * rate as usize;
            let mut slab = Vec::with_capacity(E * (bytes + 2 * (H + F)));
            for row in desc.chunks_exact_mut(12) {
                let offset = part * 4;
                row[offset] = slab.len() as u64;
                for _ in 0..bytes / 4 {
                    slab.extend_from_slice(&rand().to_le_bytes());
                }
                for (i, size) in if part == 2 { [F, H] } else { [H, F] }
                    .into_iter()
                    .enumerate()
                {
                    row[offset + i + 1] = slab.len() as u64;
                    for _ in 0..size {
                        let bits = (rand() >> 16) as u16;
                        let half = (bits & 0x8000) | (0x2980 + (bits & 0x07ff));
                        slab.extend_from_slice(&half.to_le_bytes());
                    }
                }
            }
            let dev = e.htod_bytes(&slab)?;
            let base = dev.device_ptr(&stream).0;
            for row in desc.chunks_exact_mut(12) {
                for p in &mut row[part * 4..part * 4 + 3] {
                    *p += base;
                }
            }
            slabs.push(dev);
        }
        let bank = Bank {
            _slabs: slabs,
            planes: e.htod_u64(&desc)?,
            rates,
        };
        for t in 2..=9 {
            let pairs = t * 8;
            let x = e.htod(
                &(0..t * H)
                    .map(|i| {
                        if i % 71 == 0 {
                            -0.
                        } else {
                            rand() as i32 as f32 / 1073741824.
                        }
                    })
                    .collect::<Vec<_>>(),
            )?;
            let ids = e.htod_i32(
                &(0..pairs)
                    .map(|i| ((i / 8 * 7 + i % 8 * 17 + 13) % E) as i32)
                    .collect::<Vec<_>>(),
            )?;
            let weights = e.htod(
                &(0..pairs)
                    .map(|i| ((i * 5) % 8 + 1) as f32 / 36.)
                    .collect::<Vec<_>>(),
            )?;
            let mut ws = StepPool::default();
            let mut expected = Vec::new();
            let mut run = |fused: bool, n: usize, check: bool| -> Res<f32> {
                arm(fused)?;
                if check {
                    for (name, len) in [
                        ("exl3.x", pairs * H),
                        ("exl3.y", pairs * H),
                        ("moe.partial", pairs * H),
                        ("moe.out", t * H),
                    ] {
                        ws.put_f32(name, e.htod(&vec![-1777.; len + 128])?);
                    }
                }
                let start = stream.record_event(Some(CU_EVENT_DEFAULT))?;
                for _ in 0..n {
                    let y = bank.forward(e, &mut ws, &x, &ids, &weights, t, 8, H, F, true)?;
                    ws.put_f32("moe.out", y);
                }
                let end = stream.record_event(Some(CU_EVENT_DEFAULT))?;
                let us = start.elapsed_ms(&end)? * 1000. / n as f32;
                if dispatches() != fused.then_some(n) {
                    return Err("unexpected EXL3 dispatch count".into());
                }
                if check {
                    let mut values = Vec::new();
                    for (name, len) in [
                        ("exl3.x", pairs * F),
                        ("exl3.y", pairs * H),
                        ("moe.partial", pairs * H),
                        ("moe.out", t * H),
                    ] {
                        let a = e.dtoh(&ws.f32s[name])?;
                        let extent = if name == "moe.out" { t * H } else { pairs * H };
                        if a[extent..].iter().any(|&v| v != -1777.)
                            || a[..len].iter().any(|v| !v.is_finite())
                        {
                            return Err(
                                format!("nonfinite result or guard overwrite at {name}").into()
                            );
                        }
                        values.extend(a[..len].iter().map(|x| x.to_bits()));
                    }
                    if !fused {
                        expected = values;
                    } else if values != expected {
                        let i = values.iter().zip(&expected).position(|(a, b)| a != b);
                        return Err(format!("EXL3 {rates:?} width {t}: mismatch at {i:?}").into());
                    }
                }
                Ok(us)
            };
            run(false, 1, true)?;
            run(true, 1, true)?;
            let label = format!("rates={},{},{} width={t}", rates[0], rates[1], rates[2]);
            println!(
                "{label} activation=exact product=exact rows=exact reduced=exact guards=exact"
            );
            for rep in 0..=5 {
                for fused in [rep % 2 == 0, rep % 2 != 0] {
                    let us = run(fused, REPS, false)?;
                    if rep > 0 {
                        println!("{label} rep={rep} fused={fused} iterations={REPS} us={us}");
                    }
                }
            }
        }
    }
    arm(false)
}
