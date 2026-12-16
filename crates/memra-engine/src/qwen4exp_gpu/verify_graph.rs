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
    fused_layers: usize,
    build_us: u128,
}

pub(super) struct Cache {
    weights: usize,
    multi: bool,
    fused: bool,
    segments: Vec<(Range<usize>, bool)>,
    bindings: Option<(u64, Vec<u64>)>,
    widths: BTreeMap<usize, Width>,
}

// Capturing a temporary host address can replay stale data even when
// repeated runs of the graph agree with each other. Permit only kernels
// and device copies. With both fusions and the multi-row scan, kernels
// write every rewind input directly: zero memcpy nodes is then correct.
fn census(
    graph: &CudaGraph,
    layers: usize,
    width: usize,
    multi: bool,
    fused: bool,
) -> Res<(usize, usize)> {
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
        let symbols = crate::graph_update::kernel_nodes(graph)?;
        let count = |name: &str| symbols.iter().filter(|k| k.name.contains(name)).count();
        check_nodes(
            layers,
            width,
            multi,
            fused,
            copies,
            [
                count("gdn_verify_conv4_f32"),
                count("exl3_gu_inputs"),
                count("exl3_gu_tiles"),
                count("exl3_glu_rotate"),
                count("gdn_scan_step_multi_f32"),
                count("gdn_scan_step_f32"),
            ],
        )?;
        Ok((kernels, copies))
    }
}

fn check_nodes(
    layers: usize,
    width: usize,
    multi: bool,
    fused: bool,
    copies: usize,
    counts: [usize; 6],
) -> Res<()> {
    let n = if fused { layers } else { 0 };
    let scans = if multi {
        [layers, 0]
    } else {
        [0, layers * width]
    };
    let history = if fused {
        0
    } else if width == 2 {
        5
    } else {
        3
    };
    let prefix = if multi { 0 } else { width - 1 };
    if counts != [n, n, n, n, scans[0], scans[1]] || copies != layers * (history + prefix) {
        return Err(format!(
            "verify graph census mismatch: {counts:?}, {copies} copies, {layers} layers at width {width}"
        ).into());
    }
    Ok(())
}

fn probe_mode() -> Res<bool> {
    match (verify_conv::dispatches(), verify_glu::dispatches()) {
        (Some(_), Some(_)) => Ok(true),
        (None, None) => Ok(false),
        _ => Err("verify graph needs either both verifier fusions or neither".into()),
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
        let mut segments: Vec<(Range<usize>, bool)> = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            // QSA updates its index and position-dependent KV. PLE gathers
            // host rows. Both remain in the eager walk at the original point.
            let capture = matches!(&layer.mixer, MixerW::Gdn(_)) && layer.ple.is_none();
            if let Some((range, prev)) = segments.last_mut()
                && *prev == capture
            {
                range.end += 1;
            } else {
                segments.push((i..i + 1, capture));
            }
        }
        if !segments.iter().any(|(_, capture)| *capture) {
            return Err("no eligible verify layers".into());
        }
        state.verify_graph = Some(Box::new(Cache {
            weights: self.layers.as_ptr() as usize,
            multi: gdn_mt_on(),
            fused: probe_mode()?,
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
                    "fused_layers":w.fused_layers,
                })
            })
            .collect();
        Some(
            serde_json::json!({"segments":spans, "widths":widths, "gdnmt":cache.multi, "fused":cache.fused}),
        )
    }

    /// Host dispatches include the first eager chunk and the capture callback.
    /// The callback records once and its first launch runs that work once.
    /// Count later replays separately, using the captured node census.
    pub fn verify_fusion_stats(&self) -> Option<serde_json::Value> {
        let conv = verify_conv::dispatches()?;
        let glu = verify_glu::dispatches()?;
        let extra: usize = self.verify_graph.as_ref().map_or(0, |cache| {
            cache
                .widths
                .values()
                .map(|w| w.fused_layers * w.chunks.saturating_sub(2))
                .sum()
        });
        Some(
            serde_json::json!({"conv_host":conv,"glu_host":glu,"replayed_layers":extra,
            "conv_total":conv+extra,"glu_total":glu+extra}),
        )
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
            || self.fused != probe_mode()?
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
                    let (kernels, copies) =
                        census(&entry.0, range.len(), t, self.multi, self.fused)?;
                    if self.fused {
                        w.fused_layers += range.len();
                    }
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

#[cfg(test)]
mod tests {
    use super::check_nodes;

    #[test]
    fn rewind_writes_are_required_even_when_device_copies_disappear() {
        let expected = [3, 3, 3, 3, 3, 0];
        check_nodes(3, 2, true, true, 0, expected).unwrap();
        for idx in 0..6 {
            let mut broken = expected;
            broken[idx] ^= 1;
            assert!(check_nodes(3, 2, true, true, 0, broken).is_err());
        }
        assert!(check_nodes(3, 2, true, false, 0, expected).is_err());
        check_nodes(3, 2, true, false, 15, [0, 0, 0, 0, 3, 0]).unwrap();
        check_nodes(3, 9, false, true, 24, [3, 3, 3, 3, 0, 27]).unwrap();
        assert!(check_nodes(3, 9, false, true, 23, [3, 3, 3, 3, 0, 27]).is_err());
    }
}
