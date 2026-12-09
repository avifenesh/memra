//! Execute routed GGUF experts on CPU with float activations, and compare to stock
//! GGML's packed CPU dot product. The stock library is used only by the benchmark.
use libloading::Library;
use memra_gguf::{
    GgmlType, GgufFile, dequant, dsv4_forward::dot, expert_banks::PackedExpertMatrix,
};
use memra_reference::inkling2::ops::softcapped_swiglu;
use serde_json::{Value, json};
use std::error::Error;
use std::ffi::c_void;
use std::fs;
use std::io::{self, BufRead};
use std::path::Path;
use std::time::Instant;

#[path = "inkling2_gguf_hybrid/mod.rs"]
mod hybrid;

type Encode = unsafe extern "C" fn(*const f32, *mut c_void, i64);
type Decode = unsafe extern "C" fn(*const c_void, *mut f32, i64);
type VecDot =
    unsafe extern "C" fn(i32, *mut f32, usize, *const c_void, usize, *const c_void, usize, i32);
#[repr(C)]
struct CpuTraits {
    from_float: Option<Encode>,
    dot: Option<VecDot>,
    dot_type: i32,
    rows: i64,
}

struct Stock {
    _lib: Library,
    traits: unsafe extern "C" fn(i32) -> *const CpuTraits,
    decode_q8: Decode,
}

impl Stock {
    fn open(path: &Path) -> Result<Self, Box<dyn Error>> {
        // Symbols and layout are from the benchmark's pinned b12774 ggml-cpu.h.
        unsafe {
            let lib = Library::new(path)?;
            (lib.get::<unsafe extern "C" fn()>(b"ggml_cpu_init")?)();
            let traits = *lib.get(b"ggml_get_type_traits_cpu")?;
            let decode_q8 = *lib.get(b"dequantize_row_q8_K")?;
            Ok(Self {
                _lib: lib,
                traits,
                decode_q8,
            })
        }
    }
    fn dot_and_encode(&self, ty: GgmlType) -> Result<(VecDot, Encode), &'static str> {
        unsafe {
            let weight = (self.traits)(ty as i32)
                .as_ref()
                .ok_or("missing stock IQ type")?;
            if weight.dot_type != GgmlType::Q8_K as i32 {
                return Err("stock CPU kernel requires a different activation format");
            }
            let rhs = (self.traits)(weight.dot_type)
                .as_ref()
                .ok_or("missing stock Q8_K type")?;
            Ok((
                weight.dot.ok_or("missing stock packed dot")?,
                rhs.from_float.ok_or("missing Q8_K encoder")?,
            ))
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Wide,
    Float,
    Stock,
    Residual,
}

// Independent accumulators let the compiler vectorize the reduction over FP32 activations.
fn float_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    for (aa, bb) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for lane in 0..8 {
            acc[lane] += aa[lane] * bb[lane];
        }
    }
    acc.iter().sum()
}

fn project(
    matrices: &[PackedExpertMatrix<'_>],
    inputs: &[Vec<f32>],
    threads: usize,
    mode: Mode,
    stock: &Stock,
) -> Result<Vec<f32>, &'static str> {
    let matrix = matrices[0];
    if !(inputs.len() == 1 || inputs.len() == matrices.len())
        || inputs.iter().any(|x| x.len() != matrix.width)
        || matrices
            .iter()
            .any(|m| (m.width, m.height, m.ty) != (matrix.width, matrix.height, matrix.ty))
        || !matches!(
            matrix.ty,
            GgmlType::IQ2_S | GgmlType::IQ2_XXS | GgmlType::IQ3_XXS | GgmlType::IQ4_XS
        )
    {
        return Err("unsupported or inconsistent expert projection");
    }
    let mut encoded = Vec::new();
    let mut packed_dot = None;
    if matches!(mode, Mode::Stock | Mode::Residual) {
        let (kernel, encode) = stock.dot_and_encode(matrix.ty)?;
        packed_dot = Some(kernel);
        let bytes = GgmlType::Q8_K
            .checked_nbytes(&[matrix.width as u64])
            .ok_or("invalid Q8_K input width")? as usize;
        for x in inputs {
            // GGML's Q8_K scales and block sums require aligned storage.
            let pack = |values: &[f32]| {
                let mut buf = vec![0u64; bytes.div_ceil(8)];
                unsafe {
                    encode(
                        values.as_ptr(),
                        buf.as_mut_ptr().cast(),
                        values.len() as i64,
                    )
                };
                buf
            };
            let primary = pack(x);
            let correction = (mode == Mode::Residual).then(|| {
                let mut residual = vec![0.0f32; x.len()];
                unsafe {
                    (stock.decode_q8)(
                        primary.as_ptr().cast(),
                        residual.as_mut_ptr(),
                        x.len() as i64,
                    )
                };
                for (v, &original) in residual.iter_mut().zip(x) {
                    *v = original - *v;
                }
                pack(&residual)
            });
            encoded.push((primary, correction));
        }
    }
    let mut result = vec![0.0; matrices.len() * matrix.height];
    let tile = result.len().div_ceil(threads);
    std::thread::scope(|scope| {
        for (worker, out) in result.chunks_mut(tile).enumerate() {
            let encoded = &encoded;
            scope.spawn(move || {
                let mut scratch = vec![
                    0.0;
                    if packed_dot.is_none() {
                        matrix.width
                    } else {
                        0
                    }
                ];
                for (j, y) in out.iter_mut().enumerate() {
                    let index = worker * tile + j;
                    let rank = index / matrix.height;
                    let x = if inputs.len() == 1 { 0 } else { rank };
                    let at = (index % matrix.height) * matrix.row_bytes;
                    let packed = &matrices[rank].data[at..at + matrix.row_bytes];
                    if let Some(kernel) = packed_dot {
                        let dot_packed = |rhs: &[u64]| unsafe {
                            let mut value = 0.0f32;
                            kernel(
                                matrix.width as i32,
                                &mut value,
                                0,
                                packed.as_ptr().cast(),
                                0,
                                rhs.as_ptr().cast(),
                                0,
                                1,
                            );
                            value
                        };
                        let (primary, correction) = &encoded[x];
                        *y = dot_packed(primary);
                        if let Some(residual) = correction {
                            *y += dot_packed(residual);
                        }
                    } else {
                        dequant::dequantize_into(matrix.ty, packed, &mut scratch);
                        *y = if mode == Mode::Wide {
                            dot(&scratch, &inputs[x])
                        } else {
                            float_dot(&scratch, &inputs[x])
                        };
                    }
                }
            });
        }
    });
    Ok(result)
}

fn run(model: &GgufFile, stock: &Stock, req: Value) -> Result<Value, Box<dyn Error>> {
    let layer = req["layer"].as_u64().ok_or("missing physical layer")?;
    let ids: Vec<usize> = serde_json::from_value(req["experts"].clone())?;
    let weights: Vec<f32> = serde_json::from_value(req["weights"].clone())?;
    let threads = req["threads"].as_u64().ok_or("missing thread count")? as usize;
    if ids.is_empty()
        || ids.len() != weights.len()
        || !(1..=64).contains(&threads)
        || weights.iter().any(|v| !v.is_finite())
    {
        return Err("invalid routing or thread count".into());
    }
    let mode = match req["mode"].as_str() {
        Some("wide") => Mode::Wide,
        Some("float") => Mode::Float,
        Some("stock") => Mode::Stock,
        Some("residual") => Mode::Residual,
        _ => return Err("unknown CPU operator".into()),
    };
    let gu_name = format!("blk.{layer}.ffn_gate_up_exps.weight");
    let down_name = format!("blk.{layer}.ffn_down_exps.weight");
    let gu: Vec<_> = ids
        .iter()
        .map(|&e| model.expert_matrix(&gu_name, e))
        .collect::<Result<_, _>>()?;
    let down: Vec<_> = ids
        .iter()
        .map(|&e| model.expert_matrix(&down_name, e))
        .collect::<Result<_, _>>()?;
    let hidden = gu[0].width;
    let intermediate = down[0].width;
    if gu[0].height != 2 * intermediate || down[0].height != hidden {
        return Err("fused gate/up and down geometries disagree".into());
    }
    let raw = fs::read(req["input"].as_str().ok_or("missing FP32 input")?)?;
    if raw.len() != hidden * 4 {
        return Err("wrong input extent".into());
    }
    let x = raw
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let gate_cap = req["gate_cap"].as_f64().ok_or("missing gate cap")?;
    let up_cap = req["up_cap"].as_f64().ok_or("missing up cap")?;
    if !(gate_cap > 0.0 && up_cap > 0.0) {
        return Err("invalid softcaps".into());
    }
    let (sum, timing) = host_wave(
        &gu, &down, x, &weights, threads, mode, stock, gate_cap, up_cap,
    )?;
    fs::write(
        req["out"].as_str().ok_or("missing output path")?,
        sum.iter().flat_map(|y| y.to_le_bytes()).collect::<Vec<_>>(),
    )?;
    Ok(timing)
}

#[allow(clippy::too_many_arguments)]
fn host_wave(
    gu: &[PackedExpertMatrix<'_>],
    down: &[PackedExpertMatrix<'_>],
    x: Vec<f32>,
    weights: &[f32],
    threads: usize,
    mode: Mode,
    stock: &Stock,
    gate_cap: f64,
    up_cap: f64,
) -> Result<(Vec<f32>, Value), Box<dyn Error>> {
    let hidden = gu[0].width;
    let intermediate = down[0].width;
    let start = Instant::now();
    let projected = project(gu, &[x], threads, mode, stock)?;
    let after_gu = Instant::now();
    let activated = projected
        .chunks_exact(2 * intermediate)
        .zip(weights)
        .map(|(chunk, w)| {
            let (gate, up) = chunk.split_at(intermediate);
            gate.iter()
                .zip(up)
                .map(|(g, u)| {
                    softcapped_swiglu(f64::from(*g), f64::from(*u), gate_cap, up_cap) as f32 * w
                })
                .collect()
        })
        .collect::<Vec<_>>();
    let after_act = Instant::now();
    let values = project(down, &activated, threads, mode, stock)?;
    let mut sum = vec![0f32; hidden];
    for rank in values.chunks_exact(hidden) {
        for (out, y) in sum.iter_mut().zip(rank) {
            *out += y;
        }
    }
    let end = Instant::now();
    if !sum.iter().all(|y| y.is_finite()) {
        return Err("nonfinite routed result".into());
    }
    Ok((
        sum,
        json!({"gate_up_ms":(after_gu-start).as_secs_f64()*1000.0,"activate_ms":(after_act-after_gu).as_secs_f64()*1000.0,
        "down_and_sum_ms":(end-after_act).as_secs_f64()*1000.0,"total_ms":(end-start).as_secs_f64()*1000.0,
        "packed_bytes":gu.iter().chain(down).map(|m|m.data.len()).sum::<usize>()}),
    ))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let model = GgufFile::open(args.next().ok_or("expected GGUF path")?)?;
    let stock = Stock::open(Path::new(
        &args.next().ok_or("expected pinned stock CPU library")?,
    ))?;
    let device = args
        .next()
        .map(|p| hybrid::Device::open(Path::new(&p)))
        .transpose()?;
    for line in io::stdin().lock().lines() {
        let req = serde_json::from_str(&line?)?;
        let result = match &device {
            Some(d) => d.run(&model, &stock, req)?,
            None => run(&model, &stock, req)?,
        };
        println!("{result}");
    }
    Ok(())
}
