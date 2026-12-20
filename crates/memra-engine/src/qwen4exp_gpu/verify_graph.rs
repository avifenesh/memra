//! Exact target verification on Ada. Each width owns scratch that never
//! participates in prefill or a different width's eager allocations.
use super::*;
use cudarc::driver::{CudaGraph, sys as cu};
use std::{collections::BTreeMap, ops::Range};

#[derive(Default)]
struct Width {
    graphs: Vec<GraphEntry>,
    scratch: StepPool,
    chunks: usize,
    launches: usize,
    kernels: usize,
    copies: usize,
    build_us: u128,
}

pub(super) struct Cache {
    weights: usize,
    multi: bool,
    segments: Vec<(Range<usize>, bool)>,
    bindings: Option<(u64, Vec<u64>)>,
    widths: BTreeMap<usize, Width>,
}

// Capturing a temporary host address can replay stale data even when
// repeated runs of the graph agree with each other. Permit only kernels
// and device copies (including the convolution and prefix snapshots).
fn census(graph: &CudaGraph, rewinds: bool) -> Res<(usize, usize)> {
    fn check(code: cu::CUresult) -> Res<()> {
        if code != cu::CUresult::CUDA_SUCCESS {
            return Err(format!("verify graph census: {code:?}").into());
        }
        Ok(())
    }
    let g = graph.cu_graph();
    let mut n = 0;
    // SAFETY: the graph owns these handles and is immutable during enumeration.
    unsafe {
        check(cu::cuGraphGetNodes(g, std::ptr::null_mut(), &mut n))?;
        let mut nodes = vec![std::ptr::null_mut(); n];
        check(cu::cuGraphGetNodes(g, nodes.as_mut_ptr(), &mut n))?;
        let (mut kernels, mut copies) = (0, 0);
        for node in nodes.into_iter().take(n) {
            let mut kind = std::mem::MaybeUninit::uninit();
            check(cu::cuGraphNodeGetType(node, kind.as_mut_ptr()))?;
            match kind.assume_init() {
                cu::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL => kernels += 1,
                cu::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMCPY => {
                    let mut params = std::mem::MaybeUninit::zeroed();
                    check(cu::cuGraphMemcpyNodeGetParams(node, params.as_mut_ptr()))?;
                    let p = params.assume_init();
                    if p.srcMemoryType != cu::CUmemorytype::CU_MEMORYTYPE_DEVICE
                        || p.dstMemoryType != cu::CUmemorytype::CU_MEMORYTYPE_DEVICE
                    {
                        return Err("non-device transfer in verify graph".into());
                    }
                    copies += 1;
                }
                kind => return Err(format!("unexpected verify graph node: {kind:?}").into()),
            }
        }
        // With the fused convolution armed, the kernel keeps the rewind history itself, so a
        // segment may legitimately capture no device copy.
        if kernels == 0 || (rewinds && copies == 0 && super::verify_conv::dispatches().is_none()) {
            return Err("verify graph lacks kernels or rewind copies".into());
        }
        Ok((kernels, copies))
    }
}

fn supported() -> bool {
    cfg!(memra_ada_mma)
        && step_ws_on()
        && hc_fused_gate_on()
        && hc_diet_on()
        && micro_inj_on()
        && trunk_bf16_on()
        && !trunk_w8_on()
        && verify_mt_on()
        && !verify_fused_on()
        && !prof::on()
        && router_dev_on()
        && moe_sel_path_on()
        && !router_audit_on()
        && !route_sync_diag()
}

impl Qwen4ExpGpu {
    /// Experimental single-stream probe. Never share its captures with another
    /// request, even when the prompt and proposal depth are identical.
    pub fn arm_verify_graph(&self, state: &mut Qwen4ExpState) -> Res<()> {
        if !supported()
            || state.pos != 0
            || state.verify_graph.is_some()
            || state.tp2.is_some()
            || self.exl3_head.is_none()
            || (self.hidden, self.streams, self.layers.len()) != (2048, 4, 40)
            || self.layers.len() != state.layers.len()
            || self.layers.iter().any(|l| {
                !matches!(&l.moe.bank.gate, BankHalf::Exl3(_))
                    || !route_dev_geometry(
                        l.moe.plan.expert_count as usize,
                        l.moe.plan.experts_per_token as usize,
                    )
            })
        {
            return Err(
                "verify graph requires a fresh single-card Ada EXL3 request and device routing"
                    .into(),
            );
        }
        // Segments run over half-layer units (2 * layer: mixer half, + 1: MLP half).
        let mut segments: Vec<(Range<usize>, bool)> = Vec::new();
        for u in 0..2 * self.layers.len() {
            let layer = &self.layers[u / 2];
            // QSA updates its index and position-dependent KV. PLE gathers
            // host rows. Both mixer halves remain in the eager walk at the original
            // point; every MLP half (gate read, device-routed MoE, write back) captures.
            let capture =
                u % 2 == 1 || (matches!(&layer.mixer, MixerW::Gdn(_)) && layer.ple.is_none());
            if let Some((range, prev)) = segments.last_mut()
                && *prev == capture
            {
                range.end += 1;
            } else {
                segments.push((u..u + 1, capture));
            }
        }
        if !segments.iter().any(|(_, capture)| *capture) {
            return Err("no eligible verify layers".into());
        }
        state.verify_graph = Some(Box::new(Cache {
            weights: self.layers.as_ptr() as usize,
            multi: gdn_mt_on(),
            segments,
            bindings: None,
            widths: BTreeMap::new(),
        }));
        Ok(())
    }
}

impl Qwen4ExpState {
    pub fn verify_graph_stats(&self) -> Option<serde_json::Value> {
        let cache = self.verify_graph.as_deref()?;
        let spans: Vec<_> = cache
            .segments
            .iter()
            .filter(|(_, on)| *on)
            .map(|(r, _)| [r.start, r.end])
            .collect();
        let widths: Vec<_> = cache
            .widths
            .iter()
            .map(|(t, w)| {
                serde_json::json!({
                    "width":t, "chunks":w.chunks, "captures":w.graphs.len(), "launches":w.launches,
                    "kernels":w.kernels, "device_copies":w.copies, "build_us":w.build_us,
                })
            })
            .collect();
        Some(serde_json::json!({"segments":spans, "widths":widths, "gdnmt":cache.multi}))
    }
}

impl Cache {
    pub(super) fn clear(&mut self) {
        self.widths.clear();
        self.bindings = None;
    }

    pub(super) fn check(
        &mut self,
        model: &Qwen4ExpGpu,
        e: &Engine,
        t: usize,
        ptrs: &CudaSlice<u64>,
        planes: &[u64],
    ) -> Res<()> {
        if !supported()
            || self.multi != gdn_mt_on()
            || !(2..=9).contains(&t)
            || self.weights != model.layers.as_ptr() as usize
        {
            return Err("verify graph owner, width or execution policy changed".into());
        }
        let table = ptrs.device_ptr(&e.gpu.stream()).0;
        if let Some((bound, slots)) = self.bindings.as_ref() {
            if *bound != table || slots.as_slice() != planes {
                return Err("verify graph plane addresses changed".into());
            }
        } else {
            self.bindings = Some((table, planes.to_vec()));
        }
        Ok(())
    }

    pub(super) fn execute(
        &mut self,
        e: &Engine,
        eager: &mut StepPool,
        t: usize,
        mut run: impl FnMut(&Engine, &mut StepPool, Range<usize>) -> Res<()>,
    ) -> Res<()> {
        let w = self.widths.entry(t).or_default();
        let mut index = 0;
        for (range, capture) in &self.segments {
            if !capture {
                run(e, eager, range.clone())?;
            } else if w.chunks == 0 {
                // First use parks every workspace slot at this exact width.
                run(e, &mut w.scratch, range.clone())?;
            } else {
                if w.chunks == 1 {
                    let start = std::time::Instant::now();
                    // Capture records and does not execute. A warm-up inside
                    // this call would advance the recurrent state twice.
                    let entry = e.capture_graph_retained_nowarm(|eng| {
                        run(eng, &mut w.scratch, range.clone())
                    })?;
                    // a segment holding a GDN mixer half must carry its rewind copies
                    let rewinds = range.clone().any(|u| u % 2 == 0);
                    let (kernels, copies) = census(&entry.0, rewinds)?;
                    w.kernels += kernels;
                    w.copies += copies;
                    w.build_us += start.elapsed().as_micros();
                    w.graphs.push(entry);
                }
                w.graphs[index].0.launch()?;
                w.launches += 1;
                index += 1;
            }
        }
        w.chunks += 1;
        Ok(())
    }
}
