//! Tether v4 reads the committed target state. The only sequence-dependent
//! buffers here are indices into existing QSA pages; no draft KV or replay.
use super::*;
use crate::dflash::{dflash2_guard_candidates, dflash2_walk_greedy_q};
use memra_gguf::safetensors::StShard;
use sha2::{Digest, Sha256};
use std::path::Path;

const H: usize = 2048;
const V: usize = 248320;
const QSA: [usize; 5] = [11, 19, 27, 35, 39];
const GDN: [usize; 5] = [10, 18, 26, 34, 38];
const EPS: f32 = 1e-6;
type F = CudaSlice<f32>;

/// One parallel draft. Candidates are in descending unary score order,
/// sixteen per slot, before applying the predecessor-conditioned selector.
pub struct TetherSelection {
    pub path: Vec<u32>,
    pub confidence: Vec<f32>,
    pub candidates: Vec<u32>,
    /// Sampled walks: each position's candidate probabilities (16 per position).
    pub rows: Option<Vec<f32>>,
}

/// A Tether draft: path, confidences, and for sampled walks (candidates, probabilities, 16).
pub(super) type TetherPick = (Vec<u32>, Vec<f32>, Option<(Vec<u32>, Vec<f32>, usize)>);

fn pick(sel: TetherSelection) -> TetherPick {
    let dist = sel.rows.map(|rows| (sel.candidates, rows, 16));
    (sel.path, sel.confidence, dist)
}

struct Matrix {
    w: CudaSlice<u8>,
    input: usize,
    output: usize,
}

impl Matrix {
    fn apply(&self, e: &Engine, x: &F, n: usize) -> Res<F> {
        let (k, m) = (self.input, self.output);
        if n == 0 || n > 8 || x.len() != n * k {
            return Err("Tether projection shape mismatch".into());
        }
        let mut y = e.uninit(n * m)?;
        if let Some(slab) = w8s_slab_of(e, &self.w) {
            let yp = y.device_ptr_mut(&e.gpu.stream()).0;
            w8s_launch_with(e, &slab, 0, x, k, &[(yp, m)], n, w8s_mma_tether_on())?;
            return Ok(y);
        }
        if n == 1 {
            launch_qmatvec_bf16w(e, &self.w, x, &mut y, k, m, 1, 1, 0, 0, k, 0)?;
        } else {
            launch_qmatvec_bf16w_mt(e, &self.w, 0, x, &mut y, k, m, n)?;
        }
        Ok(y)
    }
}

struct Conv {
    base: F,
    proj: Matrix,
}
struct Cross {
    norm: F,
    q: Matrix,
    o: Matrix,
    gate: F,
}
struct Layer {
    ctx: Cross,
    q_norm: F,
    gdn: Cross,
    z: Matrix,
    z_bias: F,
    head_norm: F,
    attn_conv: Conv,
    pre: F,
    qkv: Matrix,
    o: Matrix,
    adjacent: Matrix,
    adj_gate: F,
    mlp_conv: Conv,
    post: F,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

pub struct Tether {
    hc_norm: F,
    hc: Matrix,
    enorm: F,
    tok: Matrix,
    ple_norm: F,
    ple: Matrix,
    hc_gate: F,
    bias: F,
    scale: F,
    bonus_gate: F,
    emb: F,
    ple_gate: F,
    layers: Vec<Layer>,
    final_norm: F,
    out: Matrix,
    pre_head: F,
    selector: Matrix,
    pred: Vec<u8>,
    succ: Vec<u8>,
    ones: F,
    gdn_scale: F,
    /// Optional trimmed draft head (`arm_trim`): int8 rows of the target head for a token
    /// subset, ascending ids. Draft quality only; the verify head stays full-vocabulary.
    trim: Option<(super::W8sSlab, Vec<u32>)>,
}

struct Loader<'a> {
    e: &'a Engine,
    file: StShard,
}
impl Loader<'_> {
    fn raw(&self, key: &str, shape: &[usize]) -> Res<&[u8]> {
        let (info, b) = self
            .file
            .raw(key)
            .ok_or_else(|| format!("missing Tether tensor {key}"))?;
        if info.dtype != "BF16"
            || !info
                .shape
                .iter()
                .copied()
                .eq(shape.iter().map(|&d| d as u64))
            || b.len() != 2 * shape.iter().product::<usize>()
        {
            return Err(format!("invalid Tether tensor {key}").into());
        }
        Ok(b)
    }
    fn matrix(&self, key: &str, m: usize, k: usize) -> Res<Matrix> {
        let raw = self.raw(&format!("{key}.weight"), &[m, k])?;
        // Probe: `MEMRA_Q4E_TETHER_Q4SIM=1` rounds Tether's weights to int4 levels (absmax/7
        // per 32) before upload, to measure what a 4-bit drafter costs in acceptance.
        let sim: Vec<u8>;
        let raw = if std::env::var_os("MEMRA_Q4E_TETHER_Q4SIM").is_some() && k % 32 == 0 {
            let vals: Vec<f32> = raw
                .chunks_exact(2)
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                .collect();
            let mut out = Vec::with_capacity(raw.len());
            for g in vals.chunks_exact(32) {
                let amax = g.iter().fold(0f32, |a, v| a.max(v.abs()));
                let sc = if amax > 0.0 { amax / 7.0 } else { 1.0 };
                for &v in g {
                    let q = (v / sc).round().clamp(-7.0, 7.0) * sc;
                    let bits = q.to_bits();
                    let r = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
                    out.extend_from_slice(&r.to_le_bytes());
                }
            }
            sim = out;
            &sim[..]
        } else {
            raw
        };
        let mut w = self.e.htod_bytes(raw)?;
        // `w8tether`: an int8 copy of the drafter's own projections (draft quality only; the
        // target verifies every proposal).
        if w8_tether_on() && k % 32 == 0 {
            let slab = if tether4_on() && k % 256 == 0 {
                w4s_build(self.e, &w, k)?
            } else {
                w8s_build(self.e, &w, k)?
            };
            // `w8sdiet`: Matrix::apply always takes the slab once one exists, so the bf16
            // copy is dropped and a placeholder keeps the slab's key.
            if super::w8s_diet_on() {
                w = self.e.alloc_u8(256)?;
            }
            let key = w.device_ptr(&self.e.gpu.stream()).0;
            w8s_slabs()
                .lock()
                .map_err(|_| "w8s lock poisoned")?
                .insert(key, std::sync::Arc::new(slab));
        }
        Ok(Matrix {
            w,
            input: k,
            output: m,
        })
    }
    fn values(&self, key: &str, shape: &[usize], map: fn(f32) -> f32) -> Res<F> {
        let x: Vec<_> = self
            .raw(key, shape)?
            .chunks_exact(2)
            .map(|b| {
                map(f32::from_bits(
                    (u16::from_le_bytes([b[0], b[1]]) as u32) << 16,
                ))
            })
            .collect();
        self.e.htod(&x)
    }
    fn norm(&self, key: &str, d: usize) -> Res<F> {
        self.values(&format!("{key}.weight"), &[d], |v| 1. + v)
    }
    fn layer(&self, i: usize) -> Res<Layer> {
        let prefix = format!("layers.{i}");
        let mat = |s: &str, m, k| self.matrix(&format!("{prefix}.{s}"), m, k);
        let norm = |s: &str, d| self.norm(&format!("{prefix}.{s}"), d);
        let gate = |s: &str| self.values(&format!("{prefix}.{s}"), &[H], f32::tanh);
        let cross = |s: &str, k| -> Res<Cross> {
            Ok(Cross {
                norm: norm(&format!("{s}.pre_norm"), H)?,
                q: mat(&format!("{s}.q_proj"), H, H)?,
                o: mat(&format!("{s}.o_proj"), H, k)?,
                gate: gate(&format!("{s}.gate"))?,
            })
        };
        let conv = |s: &str| -> Res<Conv> {
            Ok(Conv {
                base: self.values(&format!("{prefix}.{s}.base_kernel"), &[2, 2, H], |v| v)?,
                proj: mat(&format!("{s}.kernel_projection"), 512, H)?,
            })
        };
        Ok(Layer {
            ctx: cross("ctx_attn", H)?,
            q_norm: norm("ctx_attn.q_norm", 256)?,
            gdn: cross("gdn_attn", 4096)?,
            z: mat("gdn_attn.z_proj", 32, H)?,
            z_bias: self.values(&format!("{prefix}.gdn_attn.z_bias"), &[32], |v| v)?,
            head_norm: norm("gdn_attn.head_norm", 128)?,
            attn_conv: conv("attention_conv")?,
            pre: norm("blk_attn.pre_norm", H)?,
            qkv: mat("blk_attn.qkv_proj", 3 * H, H)?,
            o: mat("blk_attn.o_proj", H, H)?,
            adjacent: mat("blk_attn.adj_proj", H, H)?,
            adj_gate: gate("blk_attn.adj_gate")?,
            mlp_conv: conv("mlp_conv")?,
            post: norm("mlp.pre_norm", H)?,
            gate: mat("mlp.gate_proj", 4096, H)?,
            up: mat("mlp.up_proj", 4096, H)?,
            down: mat("mlp.down_proj", H, 4096)?,
        })
    }
}

fn norm(e: &Engine, x: &F, w: &F, eps: f32) -> Res<F> {
    let mut y = e.uninit(x.len())?;
    e.rms_norm(x, w, &mut y, w.len(), x.len() / w.len(), eps)?;
    Ok(y)
}

fn grid(blocks: usize, rows: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks as u32, rows as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn gated_add(e: &Engine, dst: &mut F, x: &F, gate: &F, adjacent: bool) -> Res<()> {
    let f = e.func("tether_gate_add_f32");
    let stream = e.gpu.stream();
    let cfg = grid(dst.len() / 256, 1);
    let shift = if adjacent { H as i32 } else { 0 };
    unsafe {
        stream
            .launch_builder(&f)
            .arg(dst)
            .arg(x)
            .arg(gate)
            .arg(&shift)
            .launch(cfg)?;
    }
    Ok(())
}

impl Conv {
    fn residual(
        &self,
        e: &Engine,
        x: &F,
        n: usize,
        w: &F,
        body: impl FnOnce(&F) -> Res<F>,
    ) -> Res<F> {
        let a = norm(e, x, w, EPS)?;
        let coeff = self.proj.apply(e, &a, n)?;
        let mut buf = e.uninit(n * H)?;
        e.dflash2_dynconv(&a, &coeff, &self.base, &mut buf, n, H, 16, 2, 0)?;
        let y = body(&buf)?;
        e.dflash2_dynconv(&y, &coeff, &self.base, &mut buf, n, H, 16, 2, 1)?;
        let mut result = e.uninit(n * H)?;
        e.add(x, &buf, &mut result, n * H)?;
        Ok(result)
    }
}

struct Window {
    pos: CudaSlice<i32>,
    meta: CudaSlice<i32>,
    query: CudaSlice<i32>,
    n: usize,
}

/// One fixed proposal width, scoped to a single fresh generation. The graph
/// borrows the target's KV, recurrent state and draft weights. It must be
/// dropped before either model or the request state can be replaced.
pub(super) struct DraftGraph {
    graph: GraphEntry,
    win: Window,
    wide: F,
    token: F,
    ple: F,
    u: F,
    head: F,
}

impl Window {
    fn refresh(&mut self, e: &Engine, len: usize) -> Res<()> {
        let rows = positions(len);
        if rows.len() > self.pos.len() {
            return Err("Tether graph window overflow".into());
        }
        // The partial kernel uses row_meta's live count; empty splits
        // contribute (-inf,0,0) and never dereference unused positions.
        e.htod_i32_into(&mut self.pos, &rows)?;
        e.htod_i32_into(&mut self.meta, &[0, rows.len() as i32].repeat(self.n))?;
        let query: Vec<_> = (0..self.n).map(|i| (len - 1 + i) as i32).collect();
        e.htod_i32_into(&mut self.query, &query)?;
        Ok(())
    }
}

fn positions(len: usize) -> Vec<i32> {
    let sink = len.min(16);
    (0..sink)
        .chain(len.saturating_sub(1008).max(sink)..len)
        .map(|i| i as i32)
        .collect()
}

impl Window {
    fn new(e: &Engine, len: usize, n: usize) -> Res<Self> {
        if len == 0 || len > i32::MAX as usize - 8 || !(1..=8).contains(&n) {
            return Err("invalid Tether anchor or block width".into());
        }
        let rows = positions(len);
        let query = (0..n).map(|j| (len - 1 + j) as i32).collect::<Vec<_>>();
        Ok(Self {
            pos: e.htod_i32(&rows)?,
            meta: e.htod_i32(&[0, rows.len() as i32].repeat(n))?,
            query: e.htod_i32(&query)?,
            n,
        })
    }
}

impl Layer {
    fn forward(
        &self,
        e: &Engine,
        mut h: F,
        win: &Window,
        kv: FdKv<'_>,
        state: &F,
        scale: &F,
    ) -> Res<F> {
        let n = win.n;
        let input = norm(e, &h, &self.ctx.norm, EPS)?;
        let mut q = norm(e, &self.ctx.q.apply(e, &input, n)?, &self.q_norm, EPS)?;
        e.rope_neox(&mut q, &win.query, 256, 64, 8, n, 10_000_000., 1.)?;
        let mut ctx = e.uninit(n * H)?;
        launch_q4e_sdpa_fd(
            e,
            &q,
            kv,
            &mut ctx,
            &win.pos,
            &win.meta,
            256,
            8,
            2,
            n,
            win.pos.len(),
            1. / 16.,
        )?;
        gated_add(
            e,
            &mut h,
            &self.ctx.o.apply(e, &ctx, n)?,
            &self.ctx.gate,
            false,
        )?;

        let input = norm(e, &h, &self.gdn.norm, EPS)?;
        // rms(q, eps/128) / 128 == q / sqrt(sum(q^2)+eps) / sqrt(128).
        let q = norm(e, &self.gdn.q.apply(e, &input, n)?, scale, EPS / 128.)?;
        let z = self.z.apply(e, &input, n)?;
        let mut y = e.uninit(n * 4096)?;
        let stream = e.gpu.stream();
        let read = e.func("tether_gdn_read_f32");
        unsafe {
            stream
                .launch_builder(&read)
                .arg(state)
                .arg(&q)
                .arg(&mut y)
                .launch(grid(512, n))?;
        }
        let mut y = norm(e, &y, &self.head_norm, EPS)?;
        let gate = e.func("tether_gdn_gate_f32");
        unsafe {
            stream
                .launch_builder(&gate)
                .arg(&mut y)
                .arg(&z)
                .arg(&self.z_bias)
                .launch(grid(16 * n, 1))?;
        }
        gated_add(
            e,
            &mut h,
            &self.gdn.o.apply(e, &y, n)?,
            &self.gdn.gate,
            false,
        )?;

        let h = self.attn_conv.residual(e, &h, n, &self.pre, |x| {
            let qkv = self.qkv.apply(e, x, n)?;
            let part = |offset| -> Res<F> {
                let mut buf = e.uninit(n * H)?;
                e.copy_rows_strided(&qkv, &mut buf, H, n, 3 * H, offset)?;
                Ok(buf)
            };
            let mut y = e.uninit(n * H)?;
            e.sdpa_naive(
                &part(0)?,
                &part(H)?,
                &part(2 * H)?,
                &mut y,
                128,
                16,
                16,
                n,
                n,
                128f32.sqrt().recip(),
                true,
            )?;
            let mut y = self.o.apply(e, &y, n)?;
            if n > 1 {
                gated_add(
                    e,
                    &mut y,
                    &self.adjacent.apply(e, x, n)?,
                    &self.adj_gate,
                    true,
                )?;
            }
            Ok(y)
        })?;
        self.mlp_conv.residual(e, &h, n, &self.post, |x| {
            let mut y = e.uninit(n * 4096)?;
            e.silu_mul(
                &self.gate.apply(e, x, n)?,
                &self.up.apply(e, x, n)?,
                &mut y,
                n * 4096,
            )?;
            self.down.apply(e, &y, n)
        })
    }
}

fn tether_timing_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MEMRA_Q4E_TETHER_TIMING").is_some())
}

impl Tether {
    /// Bind only the published v4 export. Earlier exports with the same family
    /// name can have different tap order, feedback paths and position semantics.
    pub fn load(e: &Engine, dir: &Path) -> Res<Self> {
        // The published v4 export, and v4 retrained on the EXL3 24 GB target (same tensors,
        // tap order and positions; research/q4-ada-280-1218).
        for (name, want) in [
            (
                "config.json",
                &["b7b418a7e3312b82abdd7658ea2e3990def4bbe8fe97de51f4347ac2530919f3"][..],
            ),
            (
                "model.safetensors",
                &[
                    "608e93b278412cdcc1c1660a747bbf073453b16c20d1f4119c6360f7115fdc3e",
                    "1680e98920f8f8d3c8483f8e5a3de4453e59fbbcbd76765a4dbd64fb7fa2478b",
                ][..],
            ),
        ] {
            let mut hash = Sha256::new();
            std::io::copy(&mut std::fs::File::open(dir.join(name))?, &mut hash)?;
            let got = format!("{:x}", hash.finalize());
            if !want.contains(&got.as_str()) {
                return Err(format!("Tether v4 {name} digest mismatch").into());
            }
        }
        if trunk_w8_on() {
            return Err("Tether requires BF16 draft weights, disable trunkw8".into());
        }
        let l = Loader {
            e,
            file: StShard::open(dir.join("model.safetensors"))?,
        };
        if l.file.names().count() != 143 {
            return Err("invalid Tether tensor census".into());
        }
        let slot = |s| l.values(s, &[8, H], |v| v);
        Ok(Self {
            hc_norm: l.values("hc_norm.weight", &[4, H], |v| 1. + v)?,
            hc: l.matrix("hc_proj", 2 * H, 4 * H)?,
            enorm: l.norm("enorm", H)?,
            tok: l.matrix("tok_in_proj", H, H)?,
            ple_norm: l.norm("ple_in_norm", H)?,
            ple: l.matrix("ple_in_proj", H, H)?,
            hc_gate: slot("slot_hc_gate")?,
            bias: slot("slot_ctx_bias")?,
            scale: slot("slot_ctx_scale")?,
            bonus_gate: slot("slot_bonus_gate")?,
            emb: slot("slot_embeddings")?,
            ple_gate: slot("slot_ple_gate")?,
            layers: (0..5).map(|i| l.layer(i)).collect::<Res<_>>()?,
            final_norm: l.norm("final_norm", H)?,
            out: l.matrix("out_proj", H, H)?,
            pre_head: l.norm("pre_head_norm", H)?,
            selector: l.matrix("candidate_selector.hidden_projection", 256, H)?,
            pred: l
                .raw("candidate_selector.predecessor_codebook.weight", &[V, 256])?
                .to_vec(),
            succ: l
                .raw("candidate_selector.successor_codebook.weight", &[V, 256])?
                .to_vec(),
            ones: e.htod(&[1.; H])?,
            gdn_scale: e.htod(&[1. / 128.; 128])?,
            trim: None,
        })
    }

    fn encode(&self, e: &Engine, wide: &F, token: &F, ple: &F, n: usize) -> Res<F> {
        let mut x = e.uninit(4 * H)?;
        e.mul(
            &norm(e, wide, &self.ones, EPS)?,
            &self.hc_norm,
            &mut x,
            4 * H,
        )?;
        let hc = self.hc.apply(e, &x, 1)?;
        let tok = self.tok.apply(e, &norm(e, token, &self.enorm, EPS)?, 1)?;
        let p = self.ple.apply(e, &norm(e, ple, &self.ple_norm, EPS)?, 1)?;
        let mut h = e.uninit(n * H)?;
        let f = e.func("tether_slots_f32");
        let stream = e.gpu.stream();
        unsafe {
            stream
                .launch_builder(&f)
                .arg(&hc)
                .arg(&tok)
                .arg(&p)
                .arg(&self.hc_gate)
                .arg(&self.bias)
                .arg(&self.scale)
                .arg(&self.bonus_gate)
                .arg(&self.emb)
                .arg(&self.ple_gate)
                .arg(&mut h)
                .launch(grid(8 * n, 1))?;
        }
        Ok(h)
    }

    fn finish(&self, e: &Engine, h: &F, n: usize) -> Res<(F, F)> {
        let u = norm(e, h, &self.final_norm, EPS)?;
        let head = norm(e, &self.out.apply(e, &u, n)?, &self.pre_head, EPS)?;
        Ok((u, head))
    }

    fn select(
        &self,
        e: &Engine,
        u: &F,
        logits: &F,
        n: usize,
        bonus: u32,
        width: usize,
        map: Option<&[u32]>,
        walk: Option<&mut super::Q4eSampler>,
    ) -> Res<TetherSelection> {
        // The selector takes 16 candidates over the head (full, or the trimmed rows whose
        // ascending ids keep the tie order). Exact warp merge (score desc, then id asc).
        let (vals, ids) = e
            .topk_rows_warp(logits, n, width, 16)?
            .ok_or("Tether requires the top-16 warp selector")?;
        let proj = self.selector.apply(e, u, n)?;
        let mut ids = e.dtoh_u32(&ids)?;
        if let Some(map) = map {
            for id in ids.iter_mut() {
                *id = *map
                    .get(*id as usize)
                    .ok_or("Tether trim row out of range")?;
            }
        }
        dflash2_guard_candidates(&ids, 248077, "Tether")?;
        let (vals, proj) = e.dtoh_pair(&vals, &proj)?;
        if !vals.iter().chain(&proj).all(|x| x.is_finite()) {
            return Err("nonfinite Tether selection".into());
        }
        // Sampled requests walk the selector stochastically at the request temperature and
        // keep each position's candidate distribution for the rejection test.
        if let Some(s) = walk.filter(|s| !s.greedy() && super::block_draft::rs_on()) {
            let temp = s.temperature();
            let (path, q, rows) = memra_spec::dspark::dflash2_walk_sampled_p(
                &self.pred,
                &self.succ,
                V,
                256,
                16,
                &vals,
                &ids,
                &proj,
                bonus,
                n,
                temp,
                crate::dflash::proposal_top_p(),
                &mut || s.uniform(),
            );
            return Ok(TetherSelection {
                path,
                confidence: q,
                candidates: ids,
                rows: Some(rows),
            });
        }
        let (path, confidence) = dflash2_walk_greedy_q(
            &self.pred, &self.succ, V, 256, 16, &vals, &ids, &proj, bonus, n,
        );
        Ok(TetherSelection {
            path,
            confidence,
            candidates: ids,
            rows: None,
        })
    }

    /// Arm a trimmed draft head over `ids` (target vocabulary ids below the sampling tail).
    /// Changes what Tether proposes, never the output.
    pub fn arm_trim(&mut self, e: &Engine, m: &Qwen4ExpGpu, ids: &[u32]) -> Res<()> {
        let trim = HeadTrim::build(e, m, ids, "tether-trim")?;
        self.trim = Some((trim.slab, trim.ids));
        Ok(())
    }

    pub(super) fn validate(&self, m: &Qwen4ExpGpu) -> Res<()> {
        if m.hidden != H
            || m.streams != 4
            || m.layers.len() != 40
            || m.vocab != V
            || m.exl3_head.is_none()
            || m.sampling_tail.as_ref().map(|x| x.len()) != Some(V - 248077)
            || m.draft_trim.is_some()
        {
            return Err("incompatible Tether EXL3 target or vocabulary".into());
        }
        for (q, g) in QSA.into_iter().zip(GDN) {
            let (MixerW::Qsa(q), MixerW::Gdn(g)) = (&m.layers[q].mixer, &m.layers[g].mixer) else {
                return Err("wrong Tether target layer order".into());
            };
            if (q.attn.kv_heads, q.attn.key_head_dim, q.attn.value_head_dim) != (2, 256, 256)
                || (
                    g.plan.key_heads,
                    g.plan.value_heads,
                    g.plan.key_head_dim,
                    g.plan.value_head_dim,
                ) != (16, 32, 128, 128)
            {
                return Err("incompatible Tether attention geometry".into());
            }
        }
        let p = &m.layers[1]
            .ple
            .as_ref()
            .ok_or("Tether needs layer 1 PLE")?
            .plan;
        if (
            p.max_ngram,
            p.ngram_heads,
            p.head_embed_dim,
            p.embed_dim,
            p.eos_token_id,
        ) != (3, 16, 128, 2048, 248044)
        {
            return Err("incompatible Tether PLE".into());
        }
        Ok(())
    }

    pub(super) fn propose(
        &self,
        e: &Engine,
        m: &Qwen4ExpGpu,
        s: &mut Qwen4ExpState,
        bonus: u32,
        n: usize,
        walk: Option<&mut super::Q4eSampler>,
    ) -> Res<TetherPick> {
        Ok(pick(
            self.propose_inner(e, m, s, bonus, n, None, None, walk)?,
        ))
    }

    pub(super) fn graph_propose(
        &self,
        e: &Engine,
        m: &Qwen4ExpGpu,
        s: &mut Qwen4ExpState,
        bonus: u32,
        n: usize,
        graph: &mut Option<DraftGraph>,
        audit: bool,
        walk: Option<&mut super::Q4eSampler>,
    ) -> Res<TetherPick> {
        Ok(pick(self.propose_inner(
            e,
            m,
            s,
            bonus,
            n,
            None,
            Some((graph, audit)),
            walk,
        )?))
    }

    /// Inspect a draft on a plain decode trajectory without advancing it.
    /// Use only on a state armed by `arm_tether`, after nonempty prefill.
    pub fn inspect_selection(
        &self,
        e: &Engine,
        m: &Qwen4ExpGpu,
        s: &mut Qwen4ExpState,
        bonus: u32,
        n: usize,
    ) -> Res<TetherSelection> {
        self.validate(m)?;
        if s.pos == 0
            || s.tp2.is_some()
            || !(1..=8).contains(&n)
            || bonus >= 248077
            || s.tokens.len() != s.pos
            || s.verify
                .as_ref()
                .is_none_or(|v| !v.want_argmax || v.k_cap <= n)
        {
            return Err("invalid Tether inspection state".into());
        }
        self.propose_inner(e, m, s, bonus, n, None, None, None)
    }

    fn propose_inner(
        &self,
        e: &Engine,
        m: &Qwen4ExpGpu,
        s: &mut Qwen4ExpState,
        bonus: u32,
        n: usize,
        capture: Option<&Path>,
        replay: Option<(&mut Option<DraftGraph>, bool)>,
        walk: Option<&mut super::Q4eSampler>,
    ) -> Res<TetherSelection> {
        let len = s.pos;
        let v = s.verify.as_ref().ok_or("missing Tether residual ring")?;
        let wide_off = ((len - 1) % v.ring_rows) * 4 * H;
        let off = bonus as usize * H;
        let token = &m.embed_host[off..off + H];
        let p = m.layers[1].ple.as_ref().ok_or("missing Tether PLE")?;
        let mut ids = s.tokens[len.saturating_sub(2)..len].to_vec();
        ids.push(bonus);
        let rows = host_ngram_ids(
            &ids,
            &p.multipliers,
            &p.sizes,
            &p.offsets,
            3,
            8,
            p.plan.eos_token_id,
        );
        let t_gather = std::time::Instant::now();
        if ngram_prefetch_on() {
            p.table
                .prefetch_rows(rows[rows.len() - 16..].iter().copied(), 128);
        }
        let mut ple = [0.; H];
        for (&row, dst) in rows[rows.len() - 16..]
            .iter()
            .zip(ple.chunks_exact_mut(128))
        {
            if row as usize >= p.table.rows(128) {
                return Err("invalid Tether PLE index".into());
            }
            p.table.gather_into(row as usize, 128, dst);
        }
        let t_prep = std::time::Instant::now();
        let (u, head) = if let Some((slot, audit)) = replay {
            if slot.is_none() {
                let mut win = Window::new(e, len, n)?;
                win.pos = e.alloc_i32_zeroed(s.capacity.min(1024))?;
                win.refresh(e, len)?;
                let mut wide = e.uninit(4 * H)?;
                e.copy_range_into(&mut wide, 0, &v.wide, wide_off, 4 * H)?;
                let token = e.htod(token)?;
                let ple = e.htod(&ple)?;
                let mut u = e.uninit(n * H)?;
                let mut head = e.uninit(n * H)?;
                // Capture only the device-only trunk. The graph's transient
                // allocations die inside capture; copy outputs into stable buffers.
                let graph = e.capture_graph_retained_nowarm(|eng| {
                    let h = self.encode(eng, &wide, &token, &ple, n)?;
                    let (a, b) = self.features(eng, s, &win, h, None)?;
                    eng.copy_range_into(&mut u, 0, &a, 0, n * H)?;
                    eng.copy_range_into(&mut head, 0, &b, 0, n * H)?;
                    Ok(())
                })?;
                *slot = Some(DraftGraph {
                    graph,
                    win,
                    wide,
                    token,
                    ple,
                    u,
                    head,
                });
            } else if let Some(g) = slot.as_mut() {
                if g.win.n != n {
                    return Err("Tether graph width changed".into());
                }
                g.win.refresh(e, len)?;
                e.copy_range_into(&mut g.wide, 0, &v.wide, wide_off, 4 * H)?;
                e.htod_f32_into(token, &mut g.token)?;
                e.htod_f32_into(&ple, &mut g.ple)?;
            }
            let g = slot.as_ref().unwrap();
            let t_launch = std::time::Instant::now();
            g.graph.0.launch()?;
            if audit {
                let win = Window::new(e, len, n)?;
                let h = self.encode(e, &g.wide, &g.token, &g.ple, n)?;
                let (a, b) = self.features(e, s, &win, h, None)?;
                for (name, actual, expected) in [("selector", &g.u, &a), ("head", &g.head, &b)] {
                    let (got, reference) = e.dtoh_pair(actual, expected)?;
                    if let Some(i) = got
                        .iter()
                        .zip(reference)
                        .position(|(x, y)| !y.is_finite() || x.to_bits() != y.to_bits())
                    {
                        return Err(format!(
                            "Tether graph {name} mismatch at position {len} element {i}"
                        )
                        .into());
                    }
                }
            }
            let t_sel = std::time::Instant::now();
            let out = self.project_select(e, m, s, &g.u, &g.head, n, bonus, None, walk);
            if tether_timing_on() {
                eprintln!(
                    "[tether-timing] gather_us={} prep_us={} launch_us={} select_us={}",
                    (t_prep - t_gather).as_micros(),
                    (t_launch - t_prep).as_micros(),
                    (t_sel - t_launch).as_micros(),
                    t_sel.elapsed().as_micros()
                );
            }
            return out;
        } else {
            let win = Window::new(e, len, n)?;
            let mut wide = e.uninit(4 * H)?;
            e.copy_range_into(&mut wide, 0, &v.wide, wide_off, 4 * H)?;
            let token = e.htod(token)?;
            let ple = e.htod(&ple)?;
            let h = self.encode(e, &wide, &token, &ple, n)?;
            if let Some(dir) = capture {
                save(e, dir, "wide", &wide)?;
                save(e, dir, "embedding", &token)?;
                save(e, dir, "ple", &ple)?;
                let meta = serde_json::json!({"length":len,"slots":n,"tokens":ids,
                "multipliers":p.multipliers,"sizes":p.sizes,"offsets":p.offsets,"rows":&rows[rows.len()-16..]});
                std::fs::write(dir.join("input.json"), serde_json::to_vec(&meta)?)?;
            }
            self.features(e, s, &win, h, capture)?
        };
        self.project_select(e, m, s, &u, &head, n, bonus, capture, walk)
    }

    fn features(
        &self,
        e: &Engine,
        s: &Qwen4ExpState,
        win: &Window,
        mut h: F,
        capture: Option<&Path>,
    ) -> Res<(F, F)> {
        let len = s.pos;
        for (i, l) in self.layers.iter().enumerate() {
            let MixerState::Qsa { kv, .. } = &s.layers[QSA[i]].mixer else {
                return Err("missing QSA tap".into());
            };
            let MixerState::Gdn { state, .. } = &s.layers[GDN[i]].mixer else {
                return Err("missing GDN tap".into());
            };
            if let Some(dir) = capture {
                let (mut keys, mut values) = (e.uninit(len * 512)?, e.uninit(len * 512)?);
                match kv {
                    QsaKvStore::F32 { k, v } => {
                        e.copy_range_into(&mut keys, 0, k, 0, len * 512)?;
                        e.copy_range_into(&mut values, 0, v, 0, len * 512)?;
                    }
                    QsaKvStore::Q8Q5 { k, v, v8 } => launch_q4e_kv_dequant_rows(
                        e,
                        k,
                        v,
                        &mut keys,
                        &mut values,
                        0,
                        len,
                        512,
                        *v8,
                    )?,
                }
                save(e, dir, &format!("k{i}"), &keys)?;
                save(e, dir, &format!("v{i}"), &values)?;
                save(e, dir, &format!("s{i}"), state)?;
            }
            let kv = match kv {
                QsaKvStore::F32 { k, v } => FdKv::F32(k.slice(..), v.slice(..)),
                QsaKvStore::Q8Q5 { k, v, v8 } => FdKv::Q8Q5(k, v, *v8),
            };
            h = l.forward(e, h, win, kv, state, &self.gdn_scale)?;
            if let Some(dir) = capture {
                save(e, dir, &format!("layer{i}"), &h)?;
            }
        }
        self.finish(e, &h, win.n)
    }

    fn project_select(
        &self,
        e: &Engine,
        m: &Qwen4ExpGpu,
        s: &mut Qwen4ExpState,
        u: &F,
        head: &F,
        n: usize,
        bonus: u32,
        capture: Option<&Path>,
        walk: Option<&mut super::Q4eSampler>,
    ) -> Res<TetherSelection> {
        if let Some((slab, ids)) = self.trim.as_ref() {
            let w = ids.len();
            let mut logits = s.ws.take_f32(e, "tether.tlogits", n * w, 0)?;
            let yp = logits.device_ptr_mut(&e.gpu.stream()).0;
            super::w8s_launch_with(e, slab, 0, head, H, &[(yp, w)], n, w8s_mma_tether_on())?;
            let proposals = self.select(e, u, &logits, n, bonus, w, Some(ids), walk);
            s.ws.put_f32("tether.tlogits", logits);
            return proposals;
        }
        let mut logits = s.ws.take_f32(e, "tether.logits", n * V, 0)?;
        m.project_head(e, &mut s.ws, head, &mut logits, n)?;
        let proposals = self.select(e, u, &logits, n, bonus, V, None, walk)?;
        if let Some(dir) = capture {
            save(e, dir, "u", u)?;
            save(e, dir, "head", head)?;
            save(e, dir, "logits", &logits)?;
            std::fs::write(dir.join("path.json"), serde_json::to_vec(&proposals.path)?)?;
        }
        s.ws.put_f32("tether.logits", logits);
        Ok(proposals)
    }

    /// Exercise a real target after wrapping the residual ring and discarding
    /// a suffix. The last retained input is EOS, so the bonus resets PLE.
    pub fn capture_rewind(&self, e: &Engine, m: &Qwen4ExpGpu, dir: &Path) -> Res<()> {
        self.validate(m)?;
        std::fs::create_dir(dir)?;
        let mut s = m.alloc_state_reserve(e, 1100, 128, None)?;
        m.spec_arm_ring(e, &mut s, 9, 256)?;
        m.set_verify_want_argmax(&mut s, true)?;
        let prompt: Vec<u32> = (0..1065).map(|i| 100 + (i * 7919) % 67001).collect();
        let logits = m.prefill_extend(e, &prompt, &mut s, 128)?;
        let feed = [
            host_argmax(&logits) as u32,
            248044,
            37,
            38,
            39,
            40,
            41,
            42,
            43,
        ];
        m.forward(e, &feed, &mut s, None)?;
        let bonus = m.verify_argmax_rows(&s)?[1];
        m.verify_rewind(e, &mut s, 2)?;
        if s.pos != 1067 || s.tokens[1065..] != feed[..2] || bonus >= 248077 {
            return Err("invalid retained prefix".into());
        }
        let proposals = self
            .propose_inner(e, m, &mut s, bonus, 8, Some(dir), None, None)?
            .path;
        println!("Tether retained=2 rejected=7 bonus={bonus} proposals={proposals:?}");
        Ok(())
    }

    /// Compare every intermediate layer against an independent CPU forward.
    /// All prefixes use the same full-context reference.
    pub fn parity(&self, e: &Engine, dir: &Path) -> Res<()> {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("oracle.json"))?)?;
        let slots = serde_json::from_value::<usize>(meta["slots"].clone())?;
        if meta["tensors"] != 143
            || meta["length"] != 1067
            || !matches!(slots, 7 | 8)
            || meta["bonus"] != 314
        {
            return Err("unexpected Tether oracle geometry".into());
        }
        let path: Vec<u32> = serde_json::from_value(meta["path"].clone())?;
        if path.len() != slots || meta["path"] == meta["unary"] {
            return Err("invalid Tether selector oracle".into());
        }
        let read = |name: &str, count: usize| -> Res<Vec<f32>> {
            let b = std::fs::read(dir.join(format!("{name}.f32")))?;
            if b.len() != count * 4 {
                return Err(format!("wrong length: {name}").into());
            }
            let x: Vec<_> = b
                .chunks_exact(4)
                .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
                .collect();
            if !x.iter().all(|v| v.is_finite()) {
                return Err(format!("nonfinite oracle: {name}").into());
            }
            Ok(x)
        };
        let wide = e.htod(&read("wide", 8192)?)?;
        let tok = e.htod(&read("embedding", H)?)?;
        let ple = e.htod(&read("ple", H)?)?;
        let logits = read("logits", slots * V)?;
        let taps = (0..5)
            .map(|i| -> Res<_> {
                Ok((
                    e.htod(&read(&format!("k{i}"), 1067 * 512)?)?,
                    e.htod(&read(&format!("v{i}"), 1067 * 512)?)?,
                    e.htod(&read(&format!("s{i}"), 32 * 128 * 128)?)?,
                ))
            })
            .collect::<Res<Vec<_>>>()?;
        for n in 1..=slots {
            let mut worst = 0f32;
            let mut check = |name: &str, actual: &F| -> Res<()> {
                let reference = read(name, slots * H)?;
                let got = e.dtoh(actual)?;
                if got.len() != n * H || !got.iter().all(|x| x.is_finite()) {
                    return Err(format!("invalid {name}").into());
                }
                let scale = reference[..n * H]
                    .iter()
                    .map(|x| x.abs())
                    .fold(0f32, f32::max);
                let delta = got
                    .iter()
                    .zip(reference)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                let rel = delta / scale;
                if !rel.is_finite() || rel > 1e-5 {
                    return Err(
                        format!("Tether width {n} {name} max_abs={delta:e} rel={rel:e}").into(),
                    );
                }
                worst = worst.max(rel);
                Ok(())
            };
            let win = Window::new(e, 1067, n)?;
            let mut h = self.encode(e, &wide, &tok, &ple, n)?;
            for (i, (layer, (k, v, s))) in self.layers.iter().zip(&taps).enumerate() {
                h = layer.forward(
                    e,
                    h,
                    &win,
                    FdKv::F32(k.slice(..), v.slice(..)),
                    s,
                    &self.gdn_scale,
                )?;
                check(&format!("layer{i}"), &h)?;
            }
            let (u, head) = self.finish(e, &h, n)?;
            check("u", &u)?;
            check("head", &head)?;
            let ids = self
                .select(e, &u, &e.htod(&logits[..n * V])?, n, 314, V, None, None)?
                .path;
            if ids != path[..n] {
                return Err(format!("Tether width {n} selector mismatch: {ids:?}").into());
            }
            println!("width={n} layers=5 worst_rel_to_max={worst:e} selector={ids:?} PASS");
        }
        Ok(())
    }
}

fn save(e: &Engine, dir: &Path, name: &str, x: &F) -> Res<()> {
    let data: Vec<u8> = e.dtoh(x)?.into_iter().flat_map(f32::to_le_bytes).collect();
    std::fs::write(dir.join(format!("{name}.f32")), data)?;
    Ok(())
}

/// A trimmed draft head: int8 (or int4 under `tether4`) rows of the target's EXL3 head for
/// a token subset, decoded once from the head (head applied to basis vectors) and rounded to
/// bf16 before quantization. Drafters score candidates over it; the target verify still reads
/// the full head, so a trim moves acceptance only, never output.
pub struct HeadTrim {
    pub(super) slab: super::W8sSlab,
    pub(super) ids: Vec<u32>,
}

impl HeadTrim {
    pub fn build(e: &Engine, m: &Qwen4ExpGpu, ids: &[u32], tag: &str) -> Res<Self> {
        let head = m
            .exl3_head
            .as_ref()
            .ok_or("a trimmed draft head needs the EXL3 head")?;
        let mut ids: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&i| (i as usize) < 248077)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let n = ids.len();
        if n == 0 || n % 32 != 0 {
            return Err("a trimmed draft head wants a nonzero multiple of 32 ids".into());
        }
        const B: usize = 64;
        let mut rows = vec![0u16; n * H];
        let mut ws = super::StepPool::default();
        let mut y = e.uninit(B * V)?;
        for j0 in (0..H).step_by(B) {
            let mut basis = vec![0f32; B * H];
            for b in 0..B {
                basis[b * H + j0 + b] = 1.0;
            }
            let x = e.htod(&basis)?;
            head.apply(e, &mut ws, &x, &mut y, B)?;
            let host = e.dtoh(&y)?;
            for (r, &id) in ids.iter().enumerate() {
                for b in 0..B {
                    let v = host[b * V + id as usize];
                    // round to nearest even bf16
                    let bits = v.to_bits();
                    let round = ((bits >> 16) & 1) + 0x7fff;
                    rows[r * H + j0 + b] = ((bits + round) >> 16) as u16;
                }
            }
        }
        let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b16 = e.htod_bytes(&bytes)?;
        let slab = if super::tether4_on() {
            super::w4s_build(e, &b16, H)?
        } else {
            super::w8s_build(e, &b16, H)?
        };
        e.gpu.stream().synchronize()?;
        eprintln!(
            "[{tag}] {n} draft-head rows, {:.1} MiB",
            (slab.q.len() + 4 * slab.s.len()) as f64 / (1u64 << 20) as f64
        );
        Ok(Self { slab, ids })
    }

    /// Logits [n, ids.len()] of `rows` [n, H] over the trimmed rows.
    pub(super) fn project(&self, e: &Engine, rows: &F, out: &mut F, n: usize) -> Res<()> {
        let yp = out.device_ptr_mut(&e.gpu.stream()).0;
        super::w8s_launch_with(
            e,
            &self.slab,
            0,
            rows,
            H,
            &[(yp, self.ids.len())],
            n,
            super::w8s_mma_tether_on(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::positions;
    #[test]
    fn tether_window_includes_anchor_and_excludes_speculative_suffix() {
        for len in [1, 15, 16, 17, 1023, 1024, 1025, 1067, 14549, 122049] {
            let got = positions(len);
            let expected: Vec<_> = (0..len as i32)
                .filter(|&p| p < 16 || p >= len as i32 - 1008)
                .collect();
            assert_eq!(got, expected);
        }
    }
}
