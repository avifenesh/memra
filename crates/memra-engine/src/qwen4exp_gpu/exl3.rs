//! EXL3 storage for the existing Qwen4 executor. Expert IDs stay on the device;
//! only the selected trellises are evaluated. Dense matrices are reconstructed
//! once, before the family's GDN permutations, without another quantization.
use super::*;
pub mod verify_glu;
use memra_gguf::dequant::fp16_to_f32;
use memra_gguf::safetensors::{
    StModel,
    exl3::{Codebook, butterfly, decode_embedding_ring, reconstruct_mul1},
};

fn halves(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| fp16_to_f32(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

fn plane<'a>(model: &'a StModel, key: &str) -> Res<&'a [u8]> {
    Ok(model
        .raw(key)
        .ok_or_else(|| format!("missing EXL3 plane {key}"))?
        .1)
}

pub(super) fn embedding(model: &StModel, stem: &str, n: usize, k: usize) -> Res<Vec<f32>> {
    let raw = plane(model, &format!("{stem}.trellis"))?;
    let signs = halves(plane(model, &format!("{stem}.signs"))?);
    if k % 256 != 0
        || signs.len() != k
        || raw.len() != n * (k / 256) * 194
        || signs.iter().any(|s| s.abs() != 1.)
    {
        return Err("invalid EXL3 token embedding geometry or signs".into());
    }
    let mut data = vec![0.; n * k];
    let step = n.div_ceil(8);
    std::thread::scope(|scope| {
        for (part, rows) in data.chunks_mut(step * k).enumerate() {
            let signs = &signs;
            scope.spawn(move || {
                let start = part * step * k / 256 * 194;
                for (i, (dst, src)) in rows
                    .chunks_exact_mut(256)
                    .zip(raw[start..].chunks_exact(194))
                    .enumerate()
                {
                    decode_embedding_ring(src, 6, dst).unwrap();
                    butterfly(dst);
                    for (v, &s) in dst.iter_mut().zip(&signs[i * 256 % k..]) {
                        *v *= s / 16.;
                    }
                }
            });
        }
    });
    Ok(data)
}

pub(super) struct Ngrams {
    shards: Vec<(std::sync::Arc<memmap2::Mmap>, usize)>,
    per: usize,
    offsets: Vec<usize>,
    bias: Vec<f32>,
}

impl Ngrams {
    pub(super) fn mapped_rows(&self) -> (&[(std::sync::Arc<memmap2::Mmap>, usize)], usize) {
        (&self.shards, self.per)
    }

    pub(super) fn open(model: &StModel, names: &[String], per: usize, dim: usize) -> Res<Self> {
        let stem = names[0]
            .split_once(".shard_")
            .ok_or("invalid EXL3 shard name")?
            .0;
        let bias = halves(plane(model, &format!("{stem}.head_bias"))?);
        let ints = |suffix: &str| -> Res<Vec<usize>> {
            plane(model, &format!("{stem}.{suffix}"))?
                .chunks_exact(8)
                .map(|b| Ok(usize::try_from(i64::from_le_bytes(b.try_into()?))?))
                .collect()
        };
        let offsets = ints("head_offsets")?;
        let sizes = ints("head_vocab_sizes")?;
        let mut end = 0;
        for (&start, &len) in offsets.iter().zip(&sizes) {
            if start != end || len == 0 {
                return Err("invalid EXL3 PLE head partition".into());
            }
            end = start
                .checked_add(len)
                .ok_or("EXL3 PLE head extent overflow")?;
        }
        if dim % 8 != 0
            || per == 0
            || end == 0
            || offsets.len() != sizes.len()
            || bias.len() != dim * offsets.len()
            || end > per * names.len()
        {
            return Err("invalid EXL3 n-gram dimensions".into());
        }
        let mut shards: Vec<(std::sync::Arc<memmap2::Mmap>, usize)> = Vec::new();
        for name in names {
            let key = name.replace(".weight", ".trellis");
            let (map, _, start, len) = model
                .raw_extent(&key)
                .ok_or_else(|| format!("missing {key}"))?;
            if shards.is_empty() {
                // StModel checked the header bounds on this very mapping. The
                // row codec, unlike a linear, has no scalar marker per shard.
                let hlen = usize::try_from(u64::from_le_bytes(map[..8].try_into()?))?;
                let header: serde_json::Value = serde_json::from_slice(&map[8..8 + hlen])?;
                let meta = &header["__metadata__"];
                let count = |key: &str| meta[key].as_str().and_then(|s| s.parse::<usize>().ok());
                if meta["format"] != "exl3_ngram_trellis"
                    || meta["codebook"] != "mul1"
                    || count("K") != Some(8)
                    || count("row_dim") != Some(dim)
                    || count("shard_rows") != Some(per)
                    || count("rows") != Some(per * names.len())
                {
                    return Err("invalid EXL3 n-gram codec or shard metadata".into());
                }
            } else if !std::sync::Arc::ptr_eq(&map, &shards[0].0) {
                return Err("EXL3 n-gram shards must share the sidecar".into());
            }
            if len != per * (dim + 2) {
                return Err(format!("invalid {key} length").into());
            }
            #[cfg(unix)]
            let _ = map.advise_range(memmap2::Advice::Random, start, len);
            shards.push((map, start));
        }
        Ok(Self {
            shards,
            per,
            offsets,
            bias,
        })
    }
    pub(super) fn rows(&self) -> usize {
        self.shards.len() * self.per
    }
    pub(super) fn gather(&self, id: usize, dst: &mut [f32]) {
        let dim = dst.len();
        let head = self.offsets.partition_point(|&o| o <= id) - 1;
        let (map, base) = &self.shards[id / self.per];
        let p = base + (id % self.per) * (dim + 2);
        decode_embedding_ring(&map[p..p + dim + 2], 8, dst).expect("validated EXL3 PLE geometry");
        for (v, b) in dst.iter_mut().zip(&self.bias[head * dim..]) {
            *v += b;
        }
    }
}

struct Matrix<'a> {
    raw: &'a [u8],
    su: &'a [u8],
    sv: &'a [u8],
    rate2: usize,
}

impl<'a> Matrix<'a> {
    fn read(model: &'a StModel, name: &str, k: usize, n: usize) -> Res<Self> {
        let stem = name.trim_end_matches(".weight");
        let raw = plane(model, &format!("{stem}.trellis"))?;
        let su = plane(model, &format!("{stem}.suh"))?;
        let sv = plane(model, &format!("{stem}.svh"))?;
        let marker = plane(model, &format!("{stem}.mul1"))?;
        if k == 0 || n == 0 || k % 128 != 0 || n % 128 != 0 {
            return Err(format!("unsupported EXL3 geometry {stem}: {k}x{n}").into());
        }
        let rate2 = raw.len() / (k * n / 16);
        if marker != Codebook::Mul1.marker().1.to_le_bytes()
            || k % 128 != 0
            || n % 128 != 0
            || su.len() != 2 * k
            || sv.len() != 2 * n
            || raw.len() != k * n / 16 * rate2
            || !matches!(rate2, 6..=14 | 16)
        {
            return Err(format!("invalid MUL1 projection {stem}").into());
        }
        Ok(Self { raw, su, sv, rate2 })
    }
}

pub(super) fn dense(model: &StModel, name: &str, k: usize, n: usize) -> Res<Vec<f32>> {
    let p = Matrix::read(model, name, k, n)?;
    Ok(reconstruct_mul1(
        p.raw,
        p.rate2,
        &halves(p.su),
        &halves(p.sv),
    )?)
}

unsafe extern "C" {
    fn memra_exl3_bank(
        planes: u64,
        ids: u64,
        part: i32,
        pairs: i32,
        repeat: i32,
        k: i32,
        n: i32,
        rate2: i32,
        x: u64,
        xh: u64,
        yh: u64,
        y: u64,
        stream: *mut c_void,
    ) -> i32;
    fn memra_exl3_sum_rows(
        rows: u64,
        weights: u64,
        out: u64,
        t: i32,
        width: i32,
        selected: i32,
        stream: *mut c_void,
    ) -> i32;
    fn memra_exl3_apply_rows(
        multiplier: u32,
        bits: i32,
        rows: i32,
        k: i32,
        n: i32,
        logical_k: i32,
        emit: i32,
        dst_stride: i32,
        elem_stride: i32,
        raw: u64,
        su: u64,
        sv: u64,
        x: u64,
        xh: u64,
        yh: u64,
        y: u64,
        stream: *mut c_void,
        warp_layout: i32,
        grouped_rows: i32,
    ) -> i32;
}

pub(super) struct Head {
    raw: CudaSlice<u8>,
    su: CudaSlice<u8>,
    sv: CudaSlice<u8>,
    bits: i32,
}

impl Head {
    /// The output butterfly is independent per 128 channels. Copy eight adjacent
    /// tiles from each K stripe and the corresponding scales, never single rows.
    pub(super) fn select_blocks(&self, e: &Engine, ids: &[u32]) -> Res<Self> {
        let n = self.sv.len() / 2;
        if ids.is_empty() || ids.len() % 128 != 0 || ids.len() > n {
            return Err("EXL3 trim requires whole 128-token blocks".into());
        }
        let mut starts = Vec::with_capacity(ids.len() / 128);
        for block in ids.chunks_exact(128) {
            let start = block[0] as usize;
            if start % 128 != 0
                || start + 128 > n
                || block
                    .iter()
                    .enumerate()
                    .any(|(i, &id)| id as usize != start + i)
            {
                return Err("EXL3 trim must preserve each aligned output butterfly".into());
            }
            starts.push(start);
        }
        let gather = |src: &CudaSlice<u8>, bytes_per_col: usize| -> Res<CudaSlice<u8>> {
            let full = e.dtoh_u8(src)?;
            let mut packed = Vec::with_capacity(full.len() / n * ids.len());
            for stripe in full.chunks_exact(n * bytes_per_col) {
                for &start in &starts {
                    packed.extend_from_slice(
                        &stripe[start * bytes_per_col..(start + 128) * bytes_per_col],
                    );
                }
            }
            Ok(e.htod_bytes(&packed)?)
        };
        Ok(Self {
            raw: gather(&self.raw, 2 * self.bits as usize)?,
            su: e.htod_bytes(&e.dtoh_u8(&self.su)?)?,
            sv: gather(&self.sv, 2)?,
            bits: self.bits,
        })
    }

    pub(super) fn upload(e: &Engine, model: &StModel, k: usize, n: usize) -> Res<Self> {
        let m = Matrix::read(model, "lm_head", k, n)?;
        if m.rate2 % 2 != 0 {
            return Err("EXL3 head requires an integer rate".into());
        }
        Ok(Self {
            raw: e.htod_bytes(m.raw)?,
            su: e.htod_bytes(m.su)?,
            sv: e.htod_bytes(m.sv)?,
            bits: (m.rate2 / 2) as i32,
        })
    }
    pub(super) fn apply(
        &self,
        e: &Engine,
        ws: &mut StepPool,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        t: usize,
    ) -> Res<()> {
        let (k, n) = (self.su.len() / 2, self.sv.len() / 2);
        if x.len() < t * k || y.len() < t * n {
            return Err("EXL3 head workspace mismatch".into());
        }
        let mut xh = ws.take_f32(e, "exl3.head.x", t * k, 0)?;
        let mut yh = ws.take_f32(e, "exl3.head.y", t * n, 0)?;
        let s = e.gpu.stream();
        let err = unsafe {
            memra_exl3_apply_rows(
                Codebook::Mul1.marker().1,
                self.bits,
                t as i32,
                k as i32,
                n as i32,
                k as i32,
                n as i32,
                n as i32,
                1,
                self.raw.device_ptr(&s).0,
                self.su.device_ptr(&s).0,
                self.sv.device_ptr(&s).0,
                x.device_ptr(&s).0,
                xh.device_ptr_mut(&s).0,
                yh.device_ptr_mut(&s).0,
                y.device_ptr_mut(&s).0,
                s.cu_stream() as *mut c_void,
                1,
                2, // share packed K6/K8 head reads across 2..=9 verify rows
            )
        };
        ws.put_f32("exl3.head.x", xh);
        ws.put_f32("exl3.head.y", yh);
        if err != 0 {
            return Err(format!("EXL3 head CUDA error {err}").into());
        }
        Ok(())
    }
}

pub(super) struct Bank {
    // The descriptor table borrows pointers into these three resident slabs.
    _slabs: Vec<CudaSlice<u8>>,
    planes: CudaSlice<u64>,
    rates: [i32; 3],
}

/// Two prompt rows, nonmonotone selection, repeated expert, independent scales
/// and different gate/up/down rates. Compare to dense reconstructed matvecs.
pub fn gate_exl3_routed(e: &Engine) -> Res<String> {
    for bits in [6, 8] {
        let (k, n) = (512, 512);
        let mut seed = 353u32;
        let raw: Vec<u8> = (0..k * n * bits / 8)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            })
            .collect();
        let scales: Vec<u8> = (0..n)
            .flat_map(|i| (0x3100u16 + i as u16).to_le_bytes())
            .collect();
        let full = Head {
            raw: e.htod_bytes(&raw)?,
            su: e.htod_bytes(&scales)?,
            sv: e.htod_bytes(&scales)?,
            bits: bits as i32,
        };
        let ids: Vec<u32> = (384..512).chain(128..256).collect();
        let trim = full.select_blocks(e, &ids)?;
        if full
            .select_blocks(e, &(1..129).collect::<Vec<u32>>())
            .is_ok()
        {
            return Err("EXL3 trim accepted a split butterfly".into());
        }
        let inputs: Vec<_> = (0..10 * k).map(|i| (i as f32 * 0.71).sin()).collect();
        let mut reference = Vec::new();
        for row in inputs.chunks_exact(k) {
            let mut y = e.uninit(n)?;
            full.apply(e, &mut StepPool::default(), &e.htod(row)?, &mut y, 1)?;
            reference.extend(e.dtoh(&y)?);
        }
        for rows in 1..=10 {
            let x = e.htod(&inputs[..rows * k])?;
            let apply = |head: &Head, width| -> Res<Vec<f32>> {
                let mut y = e.uninit(rows * width)?;
                head.apply(e, &mut StepPool::default(), &x, &mut y, rows)?;
                Ok(e.dtoh(&y)?)
            };
            let expected = apply(&full, n)?;
            if expected
                .iter()
                .zip(&reference)
                .any(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
            {
                return Err(format!(
                    "EXL3 K{bits} head differs from single-row launches at width {rows}"
                )
                .into());
            }
            let got = apply(&trim, ids.len())?;
            for (i, value) in got.iter().enumerate() {
                let j = i / ids.len() * n + ids[i % ids.len()] as usize;
                if !value.is_finite() || value.to_bits() != expected[j].to_bits() {
                    return Err(format!("EXL3 K{bits} trim mismatch at {i}").into());
                }
            }
        }
    }
    let ids = [2i32, 0, 1, 2];
    let weights = [0.25f32, 0.75, 0.625, 0.375];
    let mut worst = 0f32;
    // Include both dispatch geometries: generic tiles and four-tile loads.
    let cases = [
        (256usize, 128usize, [7, 7, 8]),
        (256, 128, [8, 8, 10]),
        (256, 128, [10, 10, 10]),
        (256, 128, [12, 12, 16]),
        (1024, 512, [7, 8, 10]),
        (512, 512, [10, 10, 8]),
    ];
    for (h, ff, rates) in cases {
        let x: Vec<_> = (0..2 * h).map(|i| (i as f32 * 0.53).sin()).collect();
        let mut desc = Vec::new();
        let mut slabs = Vec::new();
        let mut matrices = Vec::new();
        for id in 0..3 {
            for (part, &rate) in rates.iter().enumerate() {
                let (k, n) = if part == 2 { (ff, h) } else { (h, ff) };
                let mut seed = (19 + id * 3 + part) as u32;
                let raw: Vec<_> = (0..k * n / 16 * rate as usize)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 24) as u8
                    })
                    .collect();
                let scales = |count, offset| -> Vec<u8> {
                    (0..count)
                        .flat_map(|i| (0x2c00u16 + ((i + offset) % 32) as u16).to_le_bytes())
                        .collect()
                };
                let su = scales(k, id);
                let sv = scales(n, part + 4);
                matrices.push(reconstruct_mul1(
                    &raw,
                    rate as usize,
                    &halves(&su),
                    &halves(&sv),
                )?);
                for bytes in [&raw, &su, &sv] {
                    let dev = e.htod_bytes(bytes)?;
                    desc.push(dev.device_ptr(&e.gpu.stream()).0);
                    slabs.push(dev);
                }
                desc.push(0);
            }
        }
        let bank = Bank {
            _slabs: slabs,
            planes: e.htod_u64(&desc)?,
            rates,
        };
        let y = bank.forward(
            e,
            &mut StepPool::default(),
            &e.htod(&x)?,
            &e.htod_i32(&ids)?,
            &e.htod(&weights)?,
            2,
            2,
            h,
            ff,
            false,
        )?;
        let got = e.dtoh(&y)?;
        let mut reference = vec![0f32; 2 * h];
        for (i, &id) in ids.iter().enumerate() {
            let dot = |part: usize, input: &[f32]| -> Vec<f32> {
                matrices[id as usize * 3 + part]
                    .chunks_exact(input.len())
                    .map(|w| w.iter().zip(input).map(|(a, b)| a * b).sum())
                    .collect()
            };
            let input = &x[i / 2 * h..(i / 2 + 1) * h];
            let act: Vec<_> = dot(0, input)
                .into_iter()
                .zip(dot(1, input))
                .map(|(g, u)| g * u / (1. + (-g).exp()))
                .collect();
            for (j, v) in dot(2, &act).into_iter().enumerate() {
                reference[i / 2 * h + j] += weights[i] * v;
            }
        }
        for (a, b) in got.iter().zip(reference) {
            if !a.is_finite() || (a - b).abs() > 1e-7 {
                return Err(format!("EXL3 {rates:?}: {a} != {b}").into());
            }
            worst = worst.max((a - b).abs());
        }
    }
    Ok(format!(
        "exl3-routed\tPASS\t{} cases, 2 rows, max_abs={worst:.3e}, K6/K8 block trim bit-identical",
        cases.len()
    ))
}

impl Bank {
    pub(super) fn upload(e: &Engine, model: &StModel, plan: &BankPlan) -> Res<ExpertBank> {
        let BankPlanSrc::PerExpert { gate, up, down } = &plan.src else {
            return Err("expected EXL3 per-expert projections".into());
        };
        let mut slabs = Vec::new();
        let mut desc = vec![0u64; 12 * plan.n_expert];
        let mut rates = [0; 3];
        for (part, proj) in [gate, up, down].iter().enumerate() {
            let mut slab = Vec::new();
            for (id, name) in proj.names.iter().enumerate() {
                let m = Matrix::read(model, name, proj.in_f, proj.out_f)?;
                if id != 0 && rates[part] != m.rate2 as i32 {
                    return Err(format!("mixed rate within {name} bank").into());
                }
                rates[part] = m.rate2 as i32;
                let at = (id * 3 + part) * 4;
                for (i, bytes) in [m.raw, m.su, m.sv].iter().enumerate() {
                    desc[at + i] = slab.len() as u64;
                    slab.extend_from_slice(bytes);
                }
            }
            let dev = e.htod_bytes(&slab)?;
            let base = dev.device_ptr(&e.gpu.stream()).0;
            for row in desc.chunks_exact_mut(12) {
                for ptr in &mut row[4 * part..4 * part + 3] {
                    *ptr += base;
                }
            }
            slabs.push(dev);
        }
        let bank = std::sync::Arc::new(Self {
            _slabs: slabs,
            planes: e.htod_u64(&desc)?,
            rates,
        });
        Ok(ExpertBank {
            gate: BankHalf::Exl3(bank.clone()),
            up: BankHalf::Exl3(bank.clone()),
            down: BankHalf::Exl3(bank),
        })
    }

    pub(super) fn forward(
        &self,
        e: &Engine,
        ws: &mut StepPool,
        x: &CudaSlice<f32>,
        ids: &CudaSlice<i32>,
        weights: &CudaSlice<f32>,
        t: usize,
        selected: usize,
        h: usize,
        ff: usize,
        verify_exact: bool,
    ) -> Res<CudaSlice<f32>> {
        let pairs = t * selected;
        if pairs > 65535 || ids.len() < pairs || weights.len() < pairs || x.len() < t * h {
            return Err("invalid EXL3 routed workspace or chunk size".into());
        }
        let mut xh = ws.take_f32(e, "exl3.x", pairs * h.max(ff), 0)?;
        let mut yh = ws.take_f32(e, "exl3.y", pairs * h.max(ff), 0)?;
        let s = e.gpu.stream();
        let stream = s.cu_stream() as *mut c_void;
        let mut g = ws.take_f32(e, "moe.yg", pairs * ff, 0)?;
        let mut u = ws.take_f32(e, "moe.yu", pairs * ff, 0)?;
        let mut act = ws.take_f32(e, "moe.act", pairs * ff, 0)?;
        let mut partial = ws.take_f32(e, "moe.partial", pairs * h, 0)?;
        let mut out = ws.take_f32(e, "moe.out", t * h, 0)?;
        let fused = verify_exact && verify_glu::eligible(self.rates, t, selected, h, ff);
        if fused {
            verify_glu::launch(e, self, ids, x, &mut xh, &mut yh, &mut partial, pairs)?;
        } else {
            let mut run =
                |part: usize, input: &CudaSlice<f32>, output: &mut CudaSlice<f32>| -> Res<()> {
                    let (k, n, repeat) = if part == 2 {
                        (ff, h, 1)
                    } else {
                        (h, ff, selected)
                    };
                    let err = unsafe {
                        memra_exl3_bank(
                            self.planes.device_ptr(&s).0,
                            ids.device_ptr(&s).0,
                            part as i32,
                            pairs as i32,
                            repeat as i32,
                            k as i32,
                            n as i32,
                            self.rates[part],
                            input.device_ptr(&s).0,
                            xh.device_ptr_mut(&s).0,
                            yh.device_ptr_mut(&s).0,
                            output.device_ptr_mut(&s).0,
                            stream,
                        )
                    };
                    if err != 0 {
                        return Err(format!("EXL3 bank {part} CUDA error {err}").into());
                    }
                    Ok(())
                };
            run(0, x, &mut g)?;
            run(1, x, &mut u)?;
            e.silu_mul(&g, &u, &mut act, pairs * ff)?;
            run(2, &act, &mut partial)?;
        }
        let err = unsafe {
            memra_exl3_sum_rows(
                partial.device_ptr(&s).0,
                weights.device_ptr(&s).0,
                out.device_ptr_mut(&s).0,
                t as i32,
                h as i32,
                selected as i32,
                stream,
            )
        };
        if err != 0 {
            return Err(format!("EXL3 reduction CUDA error {err}").into());
        }
        ws.put_f32("moe.yg", g);
        ws.put_f32("moe.yu", u);
        ws.put_f32("moe.act", act);
        ws.put_f32("moe.partial", partial);
        ws.put_f32("exl3.x", xh);
        ws.put_f32("exl3.y", yh);
        Ok(out)
    }
}
