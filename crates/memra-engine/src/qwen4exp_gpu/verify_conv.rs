//! SM89 probe for exact four-tap GDN verification. The references below
//! use the original causal convolution and the ordinary history roll.
use super::{CudaSlice, Engine, LaunchConfig, Res, launch_dwconv};
use cudarc::driver::PushKernelArg;
use std::cell::Cell;

thread_local! {
    static PROBE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Called only by the single-threaded comparison and rewind probes.
pub fn arm(on: bool) -> Res<()> {
    if on && !cfg!(memra_ada_mma) {
        return Err("verify conv probe requires an SM89 build".into());
    }
    PROBE.set(on.then_some(0));
    Ok(())
}

pub fn dispatches() -> Option<usize> {
    PROBE.get()
}

pub(super) fn enabled(t: usize, k: usize, c: usize) -> bool {
    cfg!(memra_ada_mma) && k == 4 && c == 8192 && (2..=9).contains(&t) && dispatches().is_some()
}

pub(super) fn roll(
    e: &Engine,
    hist: &mut CudaSlice<f32>,
    x: &CudaSlice<f32>,
    tmp: Option<&mut CudaSlice<f32>>,
    t: usize,
    pad: usize,
    c: usize,
) -> Res<()> {
    if t >= pad {
        e.copy_range_into(hist, 0, x, (t - pad) * c, pad * c)?;
    } else {
        let keep = pad - t;
        let tmp = tmp.ok_or("qwen4exp_gpu: gdn conv roll needs the tmp slot")?;
        e.copy_range_into(tmp, 0, hist, t * c, keep * c)?;
        e.copy_range_into(hist, 0, tmp, 0, keep * c)?;
        e.copy_range_into(hist, keep * c, x, 0, t * c)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch(
    e: &Engine,
    x: &CudaSlice<f32>,
    hist: &mut CudaSlice<f32>,
    w: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    before: &mut CudaSlice<f32>,
    raw: &mut CudaSlice<f32>,
    t: usize,
    c: usize,
) -> Res<()> {
    if !enabled(t, 4, c)
        || hist.len() < 3 * c
        || before.len() < 3 * c
        || w.len() < 4 * c
        || [x.len(), y.len(), raw.len()].into_iter().any(|n| n < t * c)
    {
        return Err("gdn_verify_conv4_f32: invalid geometry or inactive probe".into());
    }
    let f = e.func("gdn_verify_conv4_f32");
    let cfg = LaunchConfig {
        grid_dim: (c.div_ceil(64) as u32, 1, 1),
        block_dim: (64, 1, 1),
        shared_mem_bytes: 0,
    };
    let (ti, ci) = (t as i32, c as i32);
    let stream = e.stream();
    let mut b = stream.launch_builder(&f);
    b.arg(x)
        .arg(hist)
        .arg(w)
        .arg(y)
        .arg(before)
        .arg(raw)
        .arg(&ti)
        .arg(&ci);
    unsafe {
        b.launch(cfg)?;
    }
    PROBE.set(dispatches().map(|n| n + 1));
    Ok(())
}

/// Compare each value and both saved buffers with repeated single-row
/// convolution, then time the isolated chain at the measured geometry.
pub fn gate(e: &Engine) -> Res<()> {
    use cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
    const C: usize = 8192;
    const REPS: usize = 600;
    arm(true)?;
    let mut seed = 0xbee5_1234_u32;
    let mut values = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if i % 53 == 0 {
                    -0.0
                } else {
                    (seed as i32) as f32 / 536870912.0
                }
            })
            .collect()
    };
    let stream = e.stream();
    for t in 2..=9 {
        let xh = values(t * C);
        let hh = values(3 * C);
        let x = e.htod(&xh)?;
        let w = e.htod(&values(4 * C))?;
        let mut hist = e.htod(&hh)?;
        let mut before = e.zeros(3 * C)?;
        let mut raw = e.htod(&vec![-99.0; 10 * C])?;
        let mut y = e.htod(&vec![-99.0; 10 * C])?;
        let mut tmp = e.zeros(2 * C)?;
        let mut one = e.zeros(C)?;
        let mut expected = vec![-99.0; 10 * C];
        let mut expected_raw = expected.clone();
        expected_raw[..t * C].copy_from_slice(&xh);
        let mut plain = e.htod(&hh)?;
        for (i, row) in xh.chunks_exact(C).enumerate() {
            let input = e.htod(row)?;
            launch_dwconv(e, &input, &plain, &w, &mut one, 1, 3, C, 4, 1, 1)?;
            expected[i * C..(i + 1) * C].copy_from_slice(&e.dtoh(&one)?);
            roll(e, &mut plain, &input, Some(&mut tmp), 1, 3, C)?;
        }
        launch(e, &x, &mut hist, &w, &mut y, &mut before, &mut raw, t, C)?;
        for (name, a, b) in [
            ("output", expected, e.dtoh(&y)?),
            ("before", hh, e.dtoh(&before)?),
            ("raw", expected_raw, e.dtoh(&raw)?),
            ("history", e.dtoh(&plain)?, e.dtoh(&hist)?),
        ] {
            if a.len() != b.len()
                || a.iter()
                    .zip(&b)
                    .any(|(v, u)| !v.is_finite() || v.to_bits() != u.to_bits())
            {
                return Err(
                    format!("verify conv t={t} {name} differs from single-row path").into(),
                );
            }
        }
        println!("width={t} output=exact before=exact raw=exact roll=exact");
        for rep in 0..=5 {
            for fused in [rep % 2 == 0, rep % 2 != 0] {
                let start = stream.record_event(Some(CU_EVENT_DEFAULT))?;
                for _ in 0..REPS {
                    if fused {
                        launch(e, &x, &mut hist, &w, &mut y, &mut before, &mut raw, t, C)?;
                    } else {
                        e.copy_range_into(&mut before, 0, &hist, 0, 3 * C)?;
                        e.copy_range_into(&mut raw, 0, &x, 0, t * C)?;
                        launch_dwconv(e, &x, &hist, &w, &mut y, t, 3, C, 4, 1, 1)?;
                        roll(e, &mut hist, &x, Some(&mut tmp), t, 3, C)?;
                    }
                }
                let end = stream.record_event(Some(CU_EVENT_DEFAULT))?;
                let us = start.elapsed_ms(&end)? * 1000.0 / REPS as f32;
                if rep > 0 {
                    println!("width={t} rep={rep} fused={fused} iterations={REPS} us={us}");
                }
            }
        }
    }
    arm(false)
}
