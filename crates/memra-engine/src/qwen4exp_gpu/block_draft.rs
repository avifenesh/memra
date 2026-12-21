//! Greedy block proposals. Both drafters use the same target-owned verification
//! and rollback. Only DFlash2 allocates a draft KV or ingests target reads.
use super::*;
use crate::dflash::{DflashDraft, DflashKv};
use std::time::Instant;

pub(super) struct AttentionReads {
    // Indexed by the layer doing the read, in the draft FC's column order.
    columns: Vec<Option<usize>>,
    values: CudaSlice<f32>,
    width: usize,
}

impl AttentionReads {
    fn new(e: &Engine, model: &Qwen4ExpGpu, draft: &DflashDraft, rows: usize) -> Res<Self> {
        let mut columns = vec![None; model.layers.len()];
        for (i, &tap) in draft.cfg.target_layer_ids.iter().enumerate() {
            // A tap denotes the completed layer, before the next attention.
            // Reuse its successor's actual read only if nothing intervenes.
            let next = tap.checked_add(1).ok_or("tap index overflow")?;
            let layer = model.layers.get(next).ok_or("no successor for draft tap")?;
            if layer.ple.is_some() || columns[next].replace(i).is_some() {
                return Err("intervening PLE or duplicate draft tap".into());
            }
        }
        let width = draft.cfg.target_layer_ids.len() * model.hidden;
        Ok(Self {
            columns,
            values: e.uninit(rows * width)?,
            width,
        })
    }

    pub(super) fn capture(
        &mut self,
        e: &Engine,
        layer: usize,
        x: &CudaSlice<f32>,
        h: usize,
        t: usize,
    ) -> Res<()> {
        if let Some(i) = self.columns[layer] {
            e.copy_2d_dtod_async(&mut self.values, i * h, self.width, x, h, h, t)?;
        }
        Ok(())
    }

    fn ingest(&self, e: &Engine, draft: &DflashDraft, kv: &mut DflashKv, end: usize) -> Res<()> {
        let n = end
            .checked_sub(kv.len)
            .ok_or("draft KV advanced past target")?;
        if n == 0 || n > self.values.len() / self.width || end > kv.cap {
            return Err("invalid committed draft row range".into());
        }
        let pos: Vec<_> = (kv.len as i32..end as i32).collect();
        let features = draft.ctx_features(e, &self.values, n)?;
        draft.ingest_ctx(e, kv, &features, &pos, n)
    }
}

impl Qwen4ExpGpu {
    /// Teacher export for drafter training (Myron `dflash2 train`): prefill `ids` in `chunk`
    /// pieces through the tapped forward and return, per row, the drafter's tap columns
    /// ([t, taps * hidden], the reads a served round ingests) and the target's top-`k`
    /// (id, logit) pairs, value-descending. The same checkpoint, kernels and head as serving.
    pub fn teacher_rows(
        &self,
        e: &Engine,
        ids: &[u32],
        state: &mut Qwen4ExpState,
        chunk: usize,
        draft: &DflashDraft,
        k: usize,
    ) -> Res<(Vec<f32>, Vec<(u32, f32)>)> {
        if !(1..=32).contains(&k) || chunk == 0 || ids.is_empty() {
            return Err("teacher_rows: k in 1..=32, a chunk and ids".into());
        }
        let mut reads = AttentionReads::new(e, self, draft, chunk)?;
        let mut taps = Vec::with_capacity(ids.len() * reads.width);
        let mut top = Vec::with_capacity(ids.len() * k);
        for piece in ids.chunks(chunk) {
            state.ws.topk_k = k;
            let fwd = self.forward_tapped(e, piece, state, None, HeadMode::All, Some(&mut reads));
            state.ws.topk_k = 0;
            fwd?;
            let rows = std::mem::take(&mut state.ws.topk_out);
            let stride = state.ws.topk_stride.max(k);
            if rows.len() < piece.len() * stride {
                return Err("teacher_rows: top-k rows missing".into());
            }
            for r in 0..piece.len() {
                top.extend_from_slice(&rows[r * stride..r * stride + k]);
            }
            taps.extend(e.dtoh_view(&reads.values.slice(0..piece.len() * reads.width))?);
        }
        Ok((taps, top))
    }
}

pub enum BlockDraft<'a> {
    /// The drafter, plus an optional trimmed head its candidates are scored over.
    DFlash2(&'a DflashDraft, Option<&'a super::tether::HeadTrim>),
    Tether(&'a Tether),
}

struct D2State<'a> {
    draft: &'a DflashDraft,
    trim: Option<&'a super::tether::HeadTrim>,
    sess: D2Session,
}

/// One DFlash2 drafting session (the draft KV, the target taps, the mask block and the
/// captured draft forward). Owned by the caller (a serving slot) between rounds.
pub struct D2Session {
    kv: DflashKv,
    taps: AttentionReads,
    noise: Vec<f32>,
    graph: Option<D2Graph>,
    /// Captured per-round ingests, by committed row count (index = count - 1).
    ingest: Vec<Option<IngestGraph>>,
    /// Context lookup index (see `D2Session::lookup_extend`).
    lookup: Lookup,
}

/// Every 3-gram of the session's history mapped to the position after its latest occurrence,
/// indexed incrementally as tokens commit.
#[derive(Default)]
struct Lookup {
    next: std::collections::HashMap<(u32, u32, u32), usize>,
    indexed: usize,
    /// Committed tokens per round, moving averages over lookup rounds and drafter rounds, and
    /// the lookup rounds seen: lookups stay on while they commit at least what the drafter does.
    ema_look: f32,
    ema_draft: f32,
    looks: usize,
    drafts: usize,
}

impl Lookup {
    /// Lookup rounds are worth trying: the first few always, then while their average holds.
    fn allowed(&self) -> bool {
        const WARMUP: usize = 4;
        self.looks < WARMUP || self.drafts < WARMUP || self.ema_look >= self.ema_draft
    }

    fn record(&mut self, looked: bool, committed: usize) {
        const A: f32 = 0.125;
        let (ema, n) = if looked {
            (&mut self.ema_look, &mut self.looks)
        } else {
            (&mut self.ema_draft, &mut self.drafts)
        };
        *ema = if *n == 0 {
            committed as f32
        } else {
            *ema + A * (committed as f32 - *ema)
        };
        *n += 1;
    }
}

/// `MEMRA_Q4E_D2_LOOKUP` (default on; `0` off): DFlash2 rounds draw on the context
/// (`lookup_strong`, `lookup_extend`).
fn d2_lookup_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MEMRA_Q4E_D2_LOOKUP").as_deref() != Ok("0"))
}

/// A captured ingest of a fixed number of committed rows: the taps' ctx features, the draft
/// K/V projections, norm and rope, written into the ring at the device row in `meta`.
struct IngestGraph {
    entry: GraphEntry,
    /// The KV planes and the taps buffer the capture reads and writes.
    planes: Vec<u64>,
    pos: CudaSlice<i32>,
    meta: CudaSlice<i32>,
}

/// The captured full-width draft forward (default on; `MEMRA_Q4E_D2_GRAPH=0` runs it eagerly): inputs and the ring
/// offsets live in fixed buffers; recaptured when the KV planes move (ring growth).
struct D2Graph {
    entry: GraphEntry,
    planes: Vec<u64>,
    /// Captured for a window past 512 visible keys (the GQA-shared attention kernel).
    long: bool,
    noise: CudaSlice<f32>,
    pos: CudaSlice<i32>,
    meta: CudaSlice<i32>,
    out: CudaSlice<f32>,
}

fn d2_graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MEMRA_Q4E_D2_GRAPH").map_or(true, |v| v != "0"))
}

impl D2Session {
    /// Context lookup: when the history's last two tokens and `anchor` occurred earlier and
    /// what followed starts with the drafter's first proposal, that continuation (2..=n tokens)
    /// replaces the proposal. The first token stays the drafter's sample (its row stays); each
    /// later token is fixed given the first, so its proposal row is one-hot. Speculative
    /// sampling stays exact. Returns the admitted length.
    fn lookup_extend(
        &mut self,
        history: &[u32],
        anchor: u32,
        proposals: &mut [u32],
        dist: &mut Option<(Vec<u32>, Vec<f32>, usize)>,
    ) -> Option<usize> {
        if !d2_lookup_on() || proposals.is_empty() || !self.lookup.allowed() {
            return None;
        }
        self.lookup_index(history);
        let len = history.len();
        if len < 2 {
            return None;
        }
        let p = *self
            .lookup
            .next
            .get(&(history[len - 2], history[len - 1], anchor))?;
        let n = proposals.len();
        let cont = &history[p..(p + n).min(len)];
        if cont.len() < 2 || cont[0] != proposals[0] {
            return None;
        }
        let l = cont.len();
        proposals[..l].copy_from_slice(cont);
        if let Some((cand, rows, kk)) = dist.as_mut() {
            let kk = *kk;
            for (i, &x) in cont.iter().enumerate().skip(1) {
                for j in 0..kk {
                    cand[i * kk + j] = x;
                    rows[i * kk + j] = if j == 0 { 1.0 } else { 0.0 };
                }
            }
        }
        Some(l)
    }

    /// A strong context match (the last three history tokens and `anchor` occurred earlier):
    /// what followed, up to `n` tokens (at least 2), proposed with one-hot rows. The round then
    /// skips the drafter's forward.
    fn lookup_strong(&mut self, history: &[u32], anchor: u32, n: usize) -> Option<Vec<u32>> {
        if !d2_lookup_on() || !self.lookup.allowed() {
            return None;
        }
        self.lookup_index(history);
        let len = history.len();
        if len < 3 {
            return None;
        }
        let p = *self
            .lookup
            .next
            .get(&(history[len - 2], history[len - 1], anchor))?;
        if p < 4 || history[p - 4] != history[len - 3] {
            return None;
        }
        let cont = &history[p..(p + n).min(len)];
        (cont.len() >= 2).then(|| cont.to_vec())
    }

    fn lookup_index(&mut self, history: &[u32]) {
        let lk = &mut self.lookup;
        if lk.indexed > history.len() {
            lk.next.clear();
            lk.indexed = 0;
        }
        for i in lk.indexed.max(3)..=history.len() {
            lk.next
                .insert((history[i - 3], history[i - 2], history[i - 1]), i);
        }
        lk.indexed = history.len().max(lk.indexed);
    }

    /// Feed the rows committed since the last call (up to `end`) to the draft KV: a replay of
    /// the captured ingest for that row count when the drafter graph is on and the count fits
    /// a block, else the eager ingest. Same values either way.
    fn ingest_round(&mut self, e: &Engine, draft: &DflashDraft, end: usize) -> Res<()> {
        let n = end
            .checked_sub(self.kv.len)
            .ok_or("draft KV advanced past target")?;
        let width = self.taps.width;
        if !d2_graph_on()
            || n == 0
            || n > draft.cfg.block_size
            || n > self.taps.values.len() / width
            || end > self.kv.cap
        {
            return self.taps.ingest(e, draft, &mut self.kv, end);
        }
        self.kv.ensure_room(e, n)?;
        let stream = e.gpu.stream();
        let planes: Vec<u64> = self
            .kv
            .k
            .iter()
            .chain(self.kv.v.iter())
            .chain(std::iter::once(&self.taps.values))
            .map(|p| p.device_ptr(&stream).0)
            .collect();
        if self.ingest.len() < draft.cfg.block_size {
            self.ingest.resize_with(draft.cfg.block_size, || None);
        }
        if self.ingest[n - 1]
            .as_ref()
            .is_none_or(|g| g.planes != planes)
        {
            self.ingest[n - 1] = None;
            let posd = e.alloc_i32_zeroed(n)?;
            let metad = e.alloc_i32_zeroed(2)?;
            let (kv, values) = (&mut self.kv, &self.taps.values);
            // Capture records without executing; the replay below runs it.
            let entry = e.capture_graph_retained_nowarm(|eng| {
                let feats = draft.ctx_features(eng, values, n)?;
                draft.ingest_ctx_dev(eng, kv, &feats, &posd, &metad, n)
            })?;
            self.ingest[n - 1] = Some(IngestGraph {
                entry,
                planes,
                pos: posd,
                meta: metad,
            });
        }
        let g = self.ingest[n - 1].as_mut().ok_or("missing ingest graph")?;
        let pos: Vec<i32> = (self.kv.len as i32..end as i32).collect();
        let meta = [
            self.kv.phys(self.kv.len) as i32,
            self.kv.phys_floor() as i32,
        ];
        e.htod_i32_into(&mut g.pos, &pos)?;
        e.htod_i32_into(&mut g.meta, &meta)?;
        g.entry.0.launch()?;
        self.kv.len = end;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn propose(
        &mut self,
        e: &Engine,
        m: &Qwen4ExpGpu,
        s: &mut Qwen4ExpState,
        draft: &DflashDraft,
        trim: Option<&super::tether::HeadTrim>,
        anchor: u32,
        n: usize,
        walk: Option<&mut Q4eSampler>,
    ) -> Res<D2Proposal> {
        let h = m.hidden;
        let off = anchor as usize * h;
        self.noise[..h].copy_from_slice(&m.embed_host[off..off + h]);
        let b = n + 1;
        let pos: Vec<_> = (self.kv.len as i32..(self.kv.len + b) as i32).collect();
        let mut rows = e.uninit(n * h)?;
        if d2_graph_on() && b == draft.cfg.block_size {
            self.kv.ensure_room(e, b)?;
            let stream = e.gpu.stream();
            let planes: Vec<u64> = self
                .kv
                .k
                .iter()
                .chain(self.kv.v.iter())
                .map(|p| p.device_ptr(&stream).0)
                .collect();
            let meta = [
                self.kv.phys(self.kv.len) as i32,
                self.kv.phys_floor() as i32,
            ];
            let long = meta[0] as usize + b - meta[1] as usize > 512;
            if self
                .graph
                .as_ref()
                .is_none_or(|g| g.planes != planes || g.long != long)
            {
                self.graph = None;
                let noise = e.uninit(b * h)?;
                let posd = e.alloc_i32_zeroed(b)?;
                let metad = e.alloc_i32_zeroed(2)?;
                let mut out = e.uninit(b * h)?;
                let kv = &mut self.kv;
                // Capture records without executing; the replay below runs it.
                let entry = e.capture_graph_retained_nowarm(|eng| {
                    let o = draft.forward_round_dev(eng, kv, &noise, &posd, &metad, b, long)?;
                    eng.copy_range_into(&mut out, 0, &o, 0, b * h)?;
                    Ok(())
                })?;
                self.graph = Some(D2Graph {
                    entry,
                    planes,
                    long,
                    noise,
                    pos: posd,
                    meta: metad,
                    out,
                });
            }
            let g = self.graph.as_mut().ok_or("missing draft graph")?;
            e.htod_f32_into(&self.noise[..b * h], &mut g.noise)?;
            e.htod_i32_into(&mut g.pos, &pos)?;
            e.htod_i32_into(&mut g.meta, &meta)?;
            g.entry.0.launch()?;
            // DFlash2 row zero is the known anchor; Tether row zero is a proposal.
            e.copy_range_into(&mut rows, 0, &g.out, h, n * h)?;
        } else {
            let block =
                draft.forward_round(e, &mut self.kv, &e.htod(&self.noise[..b * h])?, &pos)?;
            e.copy_range_into(&mut rows, 0, &block, h, n * h)?;
        }
        let d2 = draft.dflash2.as_ref().ok_or("not a DFlash2 drafter")?;
        // Top-16 candidates over the trimmed head when one is armed, else the full head;
        // the warp top-k (score desc, id asc) replaces the sharded selector.
        let (width, name) = match trim {
            Some(t) => (t.ids.len(), "d2.tlogits"),
            None => (m.vocab, "d2.logits"),
        };
        let mut logits = s.ws.take_f32(e, name, n * width, 0)?;
        match trim {
            Some(t) => t.project(e, &rows, &mut logits, n)?,
            None => m.project_head(e, &mut s.ws, &rows, &mut logits, n)?,
        }
        let (vals, idx) = match e.topk_rows_warp(&logits, n, width, d2.top_k)? {
            Some(r) => r,
            None => e.topk_rows(&logits, n, width, d2.top_k)?,
        };
        s.ws.put_f32(name, logits);
        let hproj = e.matmul(&d2.hidden_proj, &rows, n)?;
        let unary = e.dtoh(&vals)?;
        let mut cand = e.dtoh_u32(&idx)?;
        crate::dflash::dflash2_guard_candidates(&cand, width, "DFlash2 proposal")?;
        if let Some(t) = trim {
            for c in cand.iter_mut() {
                *c = t.ids[*c as usize];
            }
        }
        let hproj = e.dtoh(&hproj)?;
        // Sampled requests walk the selector stochastically at the request temperature and
        // keep each position's candidate distribution for the rejection test.
        if let Some(s) = walk.filter(|s| !s.greedy() && rs_on()) {
            let temp = s.temperature();
            let (path, q, rows) =
                d2.walk_sampled(&unary, &cand, &hproj, anchor, n, temp, &mut || s.uniform());
            return Ok(D2Proposal {
                path,
                confidence: q,
                dist: Some((cand, rows, d2.top_k)),
            });
        }
        let (path, confidence) = d2.walk_greedy_q(&unary, &cand, &hproj, anchor, n);
        Ok(D2Proposal {
            path,
            confidence,
            dist: None,
        })
    }
}

/// A DFlash2 draft: the proposed path, each position's selector confidence, and for sampled
/// walks the candidate ids and probabilities per position (`top_k` each).
pub(super) struct D2Proposal {
    path: Vec<u32>,
    confidence: Vec<f32>,
    dist: Option<(Vec<u32>, Vec<f32>, usize)>,
}

/// Speculative sampling with soft drafts (`MEMRA_Q4E_SPEC_RS`, default on) for sampled
/// requests, DFlash2 and Tether alike.
pub(super) fn rs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MEMRA_Q4E_SPEC_RS").map_or(true, |v| v != "0"))
}

/// Draw from a (id, probability) list with one uniform; probabilities need not sum to 1.
fn draw_from(dist: &[(u32, f32)], u: f32) -> Option<u32> {
    let z: f32 = dist.iter().map(|&(_, p)| p).sum();
    if !(z > 0.0) {
        return None;
    }
    let target = u * z;
    let mut acc = 0.0f32;
    for &(id, p) in dist {
        acc += p;
        if target < acc {
            return Some(id);
        }
    }
    dist.iter()
        .rev()
        .find(|&&(_, p)| p > 0.0)
        .map(|&(id, _)| id)
}

impl Qwen4ExpGpu {
    /// Arm a single-device session before its first prompt. Restoring a prompt
    /// point requires prefilling a nonempty suffix to refresh the last wide row.
    pub fn arm_tether(
        &self,
        e: &Engine,
        state: &mut Qwen4ExpState,
        draft: &Tether,
        depth: usize,
        chunk: usize,
    ) -> Res<()> {
        draft.validate(self)?;
        if !(1..=8).contains(&depth)
            || chunk == 0
            || verify_fused_on()
            || state.pos != 0
            || state.verify.is_some()
            || state.tp2.is_some()
            || state.capacity > i32::MAX as usize - 9
        {
            return Err("invalid Tether session or verification mode".into());
        }
        self.spec_arm_ring(
            e,
            state,
            depth + 1,
            (depth + 3).max(chunk.saturating_mul(2)),
        )?;
        self.set_verify_want_argmax(state, true)
    }

    /// Verify one block after the caller has emitted the known bonus. The last
    /// returned token is the bonus for the next round. Never emit draft logits.
    pub fn tether_step(
        &self,
        e: &Engine,
        state: &mut Qwen4ExpState,
        draft: &Tether,
        bonus: u32,
        proposals: usize,
        stops: &[u32],
        sampler: Option<&mut Q4eSampler>,
        cutoff: f32,
    ) -> Res<(Vec<u32>, usize)> {
        // An armed state can also come from the generic speculative API.
        // Check the target geometry before indexing the trained taps.
        draft.validate(self)?;
        let vocab = self.vocab - self.sampling_tail.as_ref().map_or(0, |tail| tail.len());
        if state.pos == 0
            || state.tp2.is_some()
            || !(1..=8).contains(&proposals)
            || bonus as usize >= vocab
            || state.capacity.saturating_sub(state.pos) < proposals + 1
            || state
                .verify
                .as_ref()
                .is_none_or(|v| !v.want_argmax || v.k_cap <= proposals)
            || verify_fused_on()
        {
            return Err("invalid Tether step".into());
        }
        let mut sampler = sampler;
        let (ids, confidence, dist) =
            draft.propose(e, self, state, bonus, proposals, sampler.as_deref_mut())?;
        if ids.len() != proposals || confidence.len() != proposals {
            return Err("missing Tether proposal".into());
        }
        // Confidence admission: the longest prefix whose cumulative confidence stays >= cutoff.
        let admitted = d2_admit(&confidence, cutoff);
        self.verify_block(
            e,
            state,
            bonus,
            &ids[..admitted],
            stops,
            None,
            None,
            sampler,
            dist.as_ref()
                .map(|(c, q, k)| (c.as_slice(), q.as_slice(), *k)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_block(
        &self,
        e: &Engine,
        state: &mut Qwen4ExpState,
        anchor: u32,
        proposals: &[u32],
        stops: &[u32],
        taps: Option<&mut AttentionReads>,
        mut timing: Option<&mut SpecReport>,
        sampler: Option<&mut Q4eSampler>,
        dist: Option<(&[u32], &[f32], usize)>,
    ) -> Res<(Vec<u32>, usize)> {
        let vocab = self.vocab - self.sampling_tail.as_ref().map_or(0, |tail| tail.len());
        if proposals.iter().any(|&id| id as usize >= vocab) {
            return Err("invalid draft proposal".into());
        }
        let start = Instant::now();
        let mut feed = Vec::with_capacity(proposals.len() + 1);
        feed.push(anchor);
        feed.extend_from_slice(proposals);
        // Sampled verify: each row's target token is a draw from that row's filtered
        // distribution (device top-k, host draw). A draft is kept only where the draw equals
        // it, so every emitted token is a sample of the target (exact for any draft).
        let (committed, accepted) = match sampler {
            Some(s) => {
                let k = s.topk().ok_or("sampled verify needs top_k in 1..=32")?;
                state.ws.topk_k = k;
                let fwd = self.forward_tapped(e, &feed, state, None, HeadMode::All, taps);
                state.ws.topk_k = 0;
                fwd?;
                let rows = std::mem::take(&mut state.ws.topk_out);
                let stride = state.ws.topk_stride.max(k);
                if rows.len() < feed.len() * stride {
                    return Err("sampled verify top-k rows missing".into());
                }
                let row = |r: usize| &rows[r * stride..r * stride + k];
                match dist {
                    // Speculative sampling against the drafter's own distribution: accept
                    // x with probability min(1, p(x) / q(x)); on a rejection draw from the
                    // normalized residual max(0, p - q); after a full run draw the bonus
                    // from the last row. Every emitted token is a sample of the target.
                    Some((cand, qrows, kk)) => {
                        let mut out = Vec::with_capacity(feed.len());
                        let mut accepted = 0;
                        let mut ended = false;
                        for (i, &x) in proposals.iter().enumerate() {
                            let p = s.filtered_with(row(i), &proposals[..i]);
                            let qi = |y: u32| {
                                (0..kk)
                                    .find(|&j| cand[i * kk + j] == y)
                                    .map_or(0.0, |j| qrows[i * kk + j])
                            };
                            let px = p.iter().find(|&&(id, _)| id == x).map_or(0.0, |&(_, v)| v);
                            let qx = qi(x);
                            let u = s.uniform();
                            if qx > 0.0 && u * qx < px {
                                out.push(x);
                                accepted += 1;
                                if stops.contains(&x) {
                                    ended = true;
                                    break;
                                }
                                continue;
                            }
                            let resid: Vec<(u32, f32)> = p
                                .iter()
                                .map(|&(id, v)| (id, (v - qi(id)).max(0.0)))
                                .collect();
                            let u = s.uniform();
                            let y = draw_from(&resid, u)
                                .or_else(|| draw_from(&p, u))
                                .ok_or("empty target row")?;
                            out.push(y);
                            ended = true;
                            break;
                        }
                        if !ended {
                            let p = s.filtered_with(row(proposals.len()), proposals);
                            out.push(draw_from(&p, s.uniform()).ok_or("empty target row")?);
                        }
                        for &id in &out {
                            s.observe(id);
                        }
                        (out, accepted)
                    }
                    // Deterministic draft: keep it where the target's own draw equals it.
                    None => {
                        let targets: Vec<u32> = (0..feed.len())
                            .map(|r| {
                                s.sample_topk_with(row(r), &proposals[..r.min(proposals.len())])
                            })
                            .collect();
                        let mut accepted = 0;
                        let mut keep = 0;
                        for (i, &id) in targets.iter().enumerate() {
                            keep += 1;
                            if proposals.get(i) != Some(&id) {
                                break;
                            }
                            accepted += 1;
                            if stops.contains(&id) {
                                break;
                            }
                        }
                        for &id in &targets[..keep] {
                            s.observe(id);
                        }
                        (targets[..keep].to_vec(), accepted)
                    }
                }
            }
            None => {
                self.forward_tapped(e, &feed, state, None, HeadMode::All, taps)?;
                let targets = self.verify_argmax_rows(state)?.to_vec();
                let mut accepted = 0;
                let mut keep = 0;
                for (i, &id) in targets.iter().enumerate() {
                    keep += 1;
                    if proposals.get(i) != Some(&id) {
                        break;
                    }
                    accepted += 1;
                    if stops.contains(&id) {
                        break;
                    }
                }
                (targets[..keep].to_vec(), accepted)
            }
        };
        if committed.is_empty() || committed.iter().any(|&id| id as usize >= vocab) {
            return Err("missing or invalid verification rows".into());
        }
        if let Some(report) = timing.as_deref_mut() {
            report.verify_ms += start.elapsed().as_secs_f64() * 1e3;
        }
        let keep = committed.len();
        let rewind = Instant::now();
        self.verify_rewind(e, state, keep)?;
        if let Some(report) = timing {
            report.rewind_ms += rewind.elapsed().as_secs_f64() * 1e3;
        }
        Ok((committed, accepted))
    }

    /// Fresh-state, single-device probe for the five-tap EXL3 target.
    #[allow(clippy::too_many_arguments)]
    pub fn block_generate(
        &self,
        e: &Engine,
        drafter: BlockDraft<'_>,
        prompt: &[u32],
        max_new: usize,
        depth: usize,
        state: &mut Qwen4ExpState,
        chunk: usize,
        stops: &[u32],
    ) -> Res<SpecReport> {
        self.block_generate_with_admission(
            e,
            drafter,
            prompt,
            max_new,
            depth,
            state,
            chunk,
            stops,
            false,
            |q| q.len(),
        )
    }

    /// Probe variable draft and verification widths independently. Adaptive
    /// drafting caps the next block at last_accept + 1. After the parallel
    /// draft, admit a nonempty prefix using the selector's top-16 confidences.
    /// These are candidate-set scores, not calibrated acceptance probabilities.
    /// Only admitted proposals count towards `drafted` and enter target state.
    #[allow(clippy::too_many_arguments)]
    pub fn block_generate_with_admission(
        &self,
        e: &Engine,
        drafter: BlockDraft<'_>,
        prompt: &[u32],
        max_new: usize,
        depth: usize,
        state: &mut Qwen4ExpState,
        chunk: usize,
        stops: &[u32],
        adaptive: bool,
        admit: impl FnMut(&[f32]) -> usize,
    ) -> Res<SpecReport> {
        self.block_generate_probe(
            e, drafter, prompt, max_new, depth, state, chunk, stops, adaptive, false, false, admit,
            None,
        )
    }

    /// Experimental fixed-width Tether graph, retained for this request only.
    #[allow(clippy::too_many_arguments)]
    pub fn block_generate_probe(
        &self,
        e: &Engine,
        drafter: BlockDraft<'_>,
        prompt: &[u32],
        max_new: usize,
        depth: usize,
        state: &mut Qwen4ExpState,
        chunk: usize,
        stops: &[u32],
        adaptive: bool,
        graph: bool,
        audit: bool,
        mut admit: impl FnMut(&[f32]) -> usize,
        mut sampler: Option<&mut Q4eSampler>,
    ) -> Res<SpecReport> {
        if (graph && (adaptive || !matches!(&drafter, BlockDraft::Tether(_)))) || (audit && !graph)
        {
            return Err("draft graph requires fixed proposal depth and Tether".into());
        }
        let mut captured = None;
        let h = self.hidden;
        let b = match &drafter {
            BlockDraft::DFlash2(..) => 8, // mask block includes its known first row
            BlockDraft::Tether(_) => 9,   // eight proposals plus the bonus
        };
        let vocab = self.vocab - self.sampling_tail.as_ref().map_or(0, |tail| tail.len());
        if let BlockDraft::DFlash2(draft, _) = &drafter {
            let c = &draft.cfg;
            if self.exl3_head.is_none()
                || self.layers.len() != 40
                || self.streams != 4
                || c.target_layer_ids != [19, 23, 27, 31, 35]
                || c.hidden != h
                || h != 2048
                || c.is_causal != Some(true)
                || c.block_size != b
                || chunk > c.sliding_window
                || c.mask_token_id as usize != vocab
                || vocab >= self.vocab
                || draft.dflash2.as_ref().map(|d| d.vocab) != Some(self.vocab)
            {
                return Err("incompatible causal DFlash2 target, taps, mask or vocabulary".into());
            }
        } else if let BlockDraft::Tether(draft) = &drafter {
            draft.validate(self)?;
        }
        if state.pos != 0
            || state.verify.is_some()
            || verify_fused_on()
            || prompt.is_empty()
            || max_new == 0
            || !(1..b).contains(&depth)
            || chunk == 0
            || prompt.iter().any(|&id| id as usize >= vocab)
            || prompt.len().saturating_add(max_new).saturating_add(depth) > state.capacity
            || state.capacity > (i32::MAX as usize) - b
        {
            return Err("invalid block request, state or verification mode".into());
        }
        let start = Instant::now();
        let mut report = SpecReport {
            accept_hist: vec![0; depth + 1],
            ..Default::default()
        };
        self.spec_arm_ring(
            e,
            state,
            depth + 1,
            (depth + 3).max(2 * chunk.min(prompt.len())),
        )?;
        self.set_verify_want_argmax(state, true)?;
        let mut d2 = match &drafter {
            BlockDraft::Tether(_) => None,
            BlockDraft::DFlash2(draft, trim) => {
                let mask = draft.cfg.mask_token_id as usize * h;
                Some(D2State {
                    draft,
                    trim: *trim,
                    sess: D2Session {
                        kv: DflashKv::new(e, &draft.cfg, state.capacity)?,
                        taps: AttentionReads::new(e, self, draft, chunk.max(b))?,
                        noise: self.embed_host[mask..mask + h].repeat(b),
                        graph: None,
                        ingest: Vec::new(),
                        lookup: Lookup::default(),
                    },
                })
            }
        };
        let mut last = Vec::new();
        for ids in prompt.chunks(chunk) {
            // Long prompts: release pool blocks the previous chunk's transients left cached
            // (see prefill_extend_ahead).
            if state.pos >= 1 << 16 {
                e.gpu.stream().synchronize()?;
                e.pool_trim_to_zero();
            }
            if state.pos % (1 << 15) < ids.len()
                && std::env::var_os("MEMRA_Q4E_MEM_REPORT").is_some()
            {
                e.gpu.stream().synchronize()?;
                let (reserved, used) = e.pool_reserved_used();
                let (free, _) = e.ctx().mem_get_info().unwrap_or((0, 0));
                eprintln!(
                    "[mem] block prefill at {}: pool reserved {:.2} GiB used {:.2} GiB, device free {:.2} GiB",
                    state.pos,
                    reserved as f64 / (1u64 << 30) as f64,
                    used as f64 / (1u64 << 30) as f64,
                    free as f64 / (1u64 << 30) as f64
                );
            }
            let head = if state.pos + ids.len() == prompt.len() {
                HeadMode::LastRow
            } else {
                HeadMode::Skip
            };
            let logits = self.forward_tapped(
                e,
                ids,
                state,
                None,
                head,
                d2.as_mut().map(|s| &mut s.sess.taps),
            )?;
            if head == HeadMode::LastRow {
                last = logits;
            }
            if let Some(s) = &mut d2 {
                // The drafter attends a sliding window: a prompt row before the last window
                // that a decode query can see is never read. Skip those chunks and start the
                // draft KV cold (floor) at the first chunk that reaches the window.
                let window = s.draft.cfg.window_rows();
                let from = prompt.len().saturating_sub(window) / chunk * chunk;
                let start = state.pos - ids.len();
                if state.pos > from {
                    let at = Instant::now();
                    if s.sess.kv.len == 0 && start > 0 {
                        s.sess.kv = DflashKv::new_cold_at(e, &s.draft.cfg, state.capacity, start)?;
                    }
                    s.sess.taps.ingest(e, s.draft, &mut s.sess.kv, state.pos)?;
                    report.draft_prefill_ms += at.elapsed().as_secs_f64() * 1000.;
                }
            }
        }
        if last.len() != self.vocab || !last[..vocab].iter().all(|v| v.is_finite()) {
            return Err("invalid block prefill logits".into());
        }
        if sampler
            .as_ref()
            .is_some_and(|s| s.topk().is_none() && !s.greedy())
        {
            return Err("sampled block generation needs top_k in 1..=32".into());
        }
        let mut anchor = match sampler.as_deref_mut() {
            Some(s) => {
                let t = s.sample_row(&last);
                s.observe(t);
                t
            }
            None => host_argmax(&last) as u32,
        };
        report.tokens.push(anchor);
        report.first_token_ms = start.elapsed().as_secs_f64() * 1000.;
        report.prefill_ms = report.first_token_ms - report.draft_prefill_ms;
        report.draft_ms = report.draft_prefill_ms;
        let mut next_depth = depth;
        while report.tokens.len() < max_new && !stops.contains(&anchor) {
            let remaining = max_new - report.tokens.len();
            if remaining == 1 {
                let k = sampler.as_ref().and_then(|s| s.topk()).unwrap_or(1);
                let top = self.decode_step_topk(e, anchor, state, k)?;
                if top.is_empty() || !top[0].1.is_finite() {
                    return Err("invalid final target row".into());
                }
                let next = match sampler.as_deref_mut() {
                    Some(s) => {
                        let t = s.sample_topk(&top);
                        s.observe(t);
                        t
                    }
                    None => top[0].0,
                };
                report.tokens.push(next);
                report.plain_steps += 1;
                report
                    .round_wall
                    .push((report.tokens.len(), start.elapsed().as_secs_f64() * 1000.));
                break;
            }
            let at = Instant::now();
            let n = next_depth.min(remaining - 1);
            let strong = match &mut d2 {
                Some(d) => d.sess.lookup_strong(&state.tokens, anchor, n),
                None => None,
            };
            let strong_len = strong.as_ref().map(|c| c.len());
            let (mut proposals, confidence, mut dist) = if let Some(cont) = strong {
                let dist = sampler
                    .as_ref()
                    .filter(|s| !s.greedy() && rs_on())
                    .map(|_| (cont.clone(), vec![1.0f32; cont.len()], 1usize));
                let conf = vec![1.0f32; cont.len()];
                (cont, conf, dist)
            } else {
                match (&drafter, &mut d2) {
                    (BlockDraft::Tether(t), None) if graph && n == depth && report.rounds > 0 => {
                        let pick = t.graph_propose(
                            e,
                            self,
                            state,
                            anchor,
                            n,
                            &mut captured,
                            audit,
                            sampler.as_deref_mut(),
                        )?;
                        report.draft_graph_rounds += 1;
                        pick
                    }
                    (BlockDraft::Tether(t), None) => {
                        t.propose(e, self, state, anchor, n, sampler.as_deref_mut())?
                    }
                    (BlockDraft::DFlash2(..), Some(d)) => {
                        let p = d.sess.propose(
                            e,
                            self,
                            state,
                            d.draft,
                            d.trim,
                            anchor,
                            n,
                            sampler.as_deref_mut(),
                        )?;
                        (p.path, p.confidence, p.dist)
                    }
                    _ => return Err("inconsistent block draft state".into()),
                }
            };
            if strong_len.is_none() && (proposals.len() != n || confidence.len() != n) {
                return Err("invalid draft proposal".into());
            }
            let looked = match &mut d2 {
                _ if strong_len.is_some() => strong_len,
                Some(d) => d
                    .sess
                    .lookup_extend(&state.tokens, anchor, &mut proposals, &mut dist),
                None => None,
            };
            let admitted = looked.unwrap_or_else(|| admit(&confidence));
            if looked.is_some() {
                report.lookup_rounds += 1;
            }
            if !(1..=n).contains(&admitted) {
                return Err("invalid proposal prefix length".into());
            }
            report.guard_stops += usize::from(admitted < n);
            report.chain_ms += at.elapsed().as_secs_f64() * 1000.;
            let (committed, accepted) = self.verify_block(
                e,
                state,
                anchor,
                &proposals[..admitted],
                stops,
                d2.as_mut().map(|s| &mut s.sess.taps),
                Some(&mut report),
                sampler.as_deref_mut(),
                dist.as_ref()
                    .map(|(c, q, k)| (c.as_slice(), q.as_slice(), *k)),
            )?;
            anchor = *committed.last().ok_or("empty verification result")?;
            if let Some(d) = &mut d2 {
                d.sess.lookup.record(looked.is_some(), committed.len());
            }
            report.tokens.extend_from_slice(&committed);
            if adaptive {
                next_depth = depth.min(accepted + 1);
            }
            report.drafted += admitted as u64;
            report.accepted += accepted as u64;
            report.accept_hist[accepted] += 1;
            report.rounds += 1;
            if let Some(s) = &mut d2
                && report.tokens.len() < max_new
                && !stops.contains(&anchor)
            {
                // Rejecting a suffix must never advance projectors or KV over it.
                let at = Instant::now();
                s.sess.ingest_round(e, s.draft, state.pos)?;
                report.replay_ms += at.elapsed().as_secs_f64() * 1000.;
            }
            report
                .round_wall
                .push((report.tokens.len(), start.elapsed().as_secs_f64() * 1000.));
        }
        report.total_ms = start.elapsed().as_secs_f64() * 1000.;
        report.draft_ms += report.chain_ms + report.replay_ms;
        Ok(report)
    }
}

/// Confidence admission for a parallel drafter: keep the longest prefix whose cumulative
/// selector confidence stays at or above `cutoff` (at least one proposal).
fn d2_admit(q: &[f32], cutoff: f32) -> usize {
    if let Some(fixed) = d2_fixed_cost() {
        return d2_admit_rate(q, fixed);
    }
    let mut score = 1.0;
    for (i, &p) in q.iter().enumerate() {
        score *= p;
        if score < cutoff {
            return i.max(1);
        }
    }
    q.len()
}

/// `MEMRA_Q4E_D2_FIXED_COST` (verify rows, unset = the confidence cutoff): admit the draft
/// length that maximizes expected tokens per round cost, with a round costing `fixed` rows
/// of work plus one per admitted draft row. Expected tokens: one guaranteed plus the sum of
/// the cumulative confidence products.
fn d2_fixed_cost() -> Option<f32> {
    static V: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("MEMRA_Q4E_D2_FIXED_COST")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
    })
}

fn d2_admit_rate(q: &[f32], fixed: f32) -> usize {
    let (mut survival, mut expected) = (1.0f32, 1.0f32);
    let (mut best, mut len) = (expected / fixed, 0usize);
    for (i, &p) in q.iter().enumerate() {
        survival *= p;
        expected += survival;
        let rate = expected / (fixed + (i + 1) as f32);
        if rate > best {
            best = rate;
            len = i + 1;
        }
    }
    len.max(1)
}

impl Qwen4ExpGpu {
    /// The target, taps, mask and vocabulary contract of the causal Qwen4 DFlash2 drafter.
    pub fn d2_check(&self, draft: &DflashDraft, chunk: usize) -> Res<()> {
        let c = &draft.cfg;
        let vocab = self.vocab - self.sampling_tail.as_ref().map_or(0, |tail| tail.len());
        if self.exl3_head.is_none()
            || self.layers.len() != 40
            || self.streams != 4
            || c.target_layer_ids != [19, 23, 27, 31, 35]
            || c.hidden != self.hidden
            || c.is_causal != Some(true)
            || c.block_size != 8
            || chunk > c.sliding_window
            || c.mask_token_id as usize != vocab
            || draft.dflash2.as_ref().map(|d| d.vocab) != Some(self.vocab)
        {
            return Err("incompatible causal DFlash2 target, taps, mask or vocabulary".into());
        }
        Ok(())
    }

    /// Arm a fresh single-device state for DFlash2 drafting (before its first prompt row) and
    /// open its drafting session.
    pub fn arm_dflash2(
        &self,
        e: &Engine,
        state: &mut Qwen4ExpState,
        draft: &DflashDraft,
        chunk: usize,
    ) -> Res<D2Session> {
        self.d2_check(draft, chunk)?;
        if state.pos != 0 || state.verify.is_some() || state.tp2.is_some() || verify_fused_on() {
            return Err("invalid DFlash2 session or verification mode".into());
        }
        let depth = draft.cfg.block_size - 1;
        self.spec_arm_ring(e, state, depth + 1, (depth + 3).max(2 * chunk))?;
        self.set_verify_want_argmax(state, true)?;
        self.d2_session(e, state, draft, chunk, None)
    }

    /// A drafting session for an armed state: cold at `state.pos`, or rebuilt from a tail
    /// exported at that position (`d2_export`).
    pub fn d2_session(
        &self,
        e: &Engine,
        state: &Qwen4ExpState,
        draft: &DflashDraft,
        chunk: usize,
        tail: Option<&crate::dflash::DflashKvTail>,
    ) -> Res<D2Session> {
        let h = self.hidden;
        let b = draft.cfg.block_size;
        let mask = draft.cfg.mask_token_id as usize * h;
        let kv = match tail.filter(|t| t.len == state.pos) {
            Some(t) => DflashKv::from_tail(e, &draft.cfg, state.capacity, t)
                .ok_or("DFlash2 tail import refused")?,
            None if state.pos == 0 => DflashKv::new(e, &draft.cfg, state.capacity)?,
            None => DflashKv::new_cold_at(e, &draft.cfg, state.capacity, state.pos)?,
        };
        Ok(D2Session {
            kv,
            taps: AttentionReads::new(e, self, draft, chunk.max(b))?,
            noise: self.embed_host[mask..mask + h].repeat(b),
            graph: None,
            ingest: Vec::new(),
            lookup: Lookup::default(),
        })
    }

    /// The draft KV rows a restore at `upto` needs (call right after prefilling to `upto`).
    pub fn d2_export(
        &self,
        e: &Engine,
        sess: &D2Session,
        upto: usize,
    ) -> Option<crate::dflash::DflashKvTail> {
        sess.kv.export_tail(e, upto)
    }

    /// Prefill `ids` (one chunk, at most the session's chunk rows) through the tapped forward
    /// and feed its rows to the draft KV, gathering `upcoming`'s PLE rows on host threads
    /// meanwhile. `need`: the earliest position a draft-KV reader will look back from (the
    /// prompt end, or an earlier snapshot point the caller exports at); rows more than a
    /// drafter window before it are never read. Returns the last row's logits.
    #[allow(clippy::too_many_arguments)]
    pub fn d2_prefill(
        &self,
        e: &Engine,
        state: &mut Qwen4ExpState,
        sess: &mut D2Session,
        draft: &DflashDraft,
        ids: &[u32],
        upcoming: &[u32],
        need: usize,
    ) -> Res<Vec<f32>> {
        if ids.is_empty() {
            return Err("empty DFlash2 prefill chunk".into());
        }
        self.prefill_ahead_inner(
            e,
            ids,
            state,
            ids.len(),
            upcoming,
            Some((sess, draft, need)),
        )
    }

    /// One tapped prefill forward plus the draft-KV ingest of its rows. The drafter attends a
    /// sliding window, so a chunk that ends a full window before `need` is never read: its
    /// ingest is skipped and the draft KV restarts cold at the first chunk that reaches it.
    pub(super) fn d2_forward_chunk(
        &self,
        e: &Engine,
        state: &mut Qwen4ExpState,
        sess: &mut D2Session,
        draft: &DflashDraft,
        ids: &[u32],
        head: HeadMode,
        need: usize,
    ) -> Res<Vec<f32>> {
        let start = state.pos;
        let logits = self.forward_tapped(e, ids, state, None, head, Some(&mut sess.taps))?;
        if state.pos <= need.saturating_sub(draft.cfg.window_rows()) {
            return Ok(logits);
        }
        if sess.kv.len != start {
            sess.kv = DflashKv::new_cold_at(e, &draft.cfg, state.capacity, start)?;
        }
        sess.taps.ingest(e, draft, &mut sess.kv, state.pos)?;
        Ok(logits)
    }

    /// One greedy DFlash2 round after the caller emitted `bonus`: draft up to `n` tokens,
    /// admit the confident prefix (`cutoff`), verify on the target, feed the committed rows
    /// to the draft KV. Returns (committed tokens, accepted, admitted); the last committed
    /// token is the next round's bonus.
    #[allow(clippy::too_many_arguments)]
    pub fn d2_step(
        &self,
        e: &Engine,
        state: &mut Qwen4ExpState,
        sess: &mut D2Session,
        draft: &DflashDraft,
        trim: Option<&super::tether::HeadTrim>,
        bonus: u32,
        n: usize,
        cutoff: f32,
        stops: &[u32],
        sampler: Option<&mut Q4eSampler>,
    ) -> Res<(Vec<u32>, usize, usize)> {
        let vocab = self.vocab - self.sampling_tail.as_ref().map_or(0, |tail| tail.len());
        if state.pos == 0
            || !(1..draft.cfg.block_size).contains(&n)
            || bonus as usize >= vocab
            || state.capacity.saturating_sub(state.pos) < n + 1
            || state.verify.as_ref().is_none_or(|v| !v.want_argmax)
        {
            return Err("invalid DFlash2 step".into());
        }
        let mut sampler = sampler;
        let strong = sess.lookup_strong(&state.tokens, bonus, n);
        let mut looked = strong.is_some();
        let (proposals, dist, admitted) = if let Some(cont) = strong {
            // one-hot rows: each copied token is fixed given the history
            let dist = sampler
                .as_ref()
                .filter(|s| !s.greedy() && rs_on())
                .map(|_| (cont.clone(), vec![1.0f32; cont.len()], 1usize));
            let l = cont.len();
            (cont, dist, l)
        } else {
            let D2Proposal {
                path: mut proposals,
                confidence,
                mut dist,
            } = sess.propose(
                e,
                self,
                state,
                draft,
                trim,
                bonus,
                n,
                sampler.as_deref_mut(),
            )?;
            if proposals.len() != n || confidence.len() != n {
                return Err("invalid DFlash2 proposal".into());
            }
            let ext = sess.lookup_extend(&state.tokens, bonus, &mut proposals, &mut dist);
            looked |= ext.is_some();
            let admitted = ext.unwrap_or_else(|| d2_admit(&confidence, cutoff));
            (proposals, dist, admitted)
        };
        let (committed, accepted) = self.verify_block(
            e,
            state,
            bonus,
            &proposals[..admitted],
            stops,
            Some(&mut sess.taps),
            None,
            sampler,
            dist.as_ref()
                .map(|(c, q, k)| (c.as_slice(), q.as_slice(), *k)),
        )?;
        sess.lookup.record(looked, committed.len());
        sess.ingest_round(e, draft, state.pos)?;
        Ok((committed, accepted, admitted))
    }
}
