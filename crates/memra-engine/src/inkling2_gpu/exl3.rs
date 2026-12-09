//! GPU projections and a byte-bounded cache of routed EXL3 experts. Source tensor planes are borrowed.
use super::*;
use cudarc::driver::CudaViewMut;
use memra_gguf::model_packs::inkling2::exl3::{Exl3Expert, Exl3TextWeights};
use memra_gguf::safetensors::exl3::{Codebook, Exl3Projection};
use std::collections::{HashMap, HashSet};

fn exl3_mma_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MEMRA_INKLING_EXL3_MMA").as_deref() == Ok("1"))
}

unsafe extern "C" {
    fn memra_exl3_set_mma(enabled: i32);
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
    fn memra_exl3_routed(
        multiplier: u32,
        planes: u64,
        pair_map: u64,
        part: i32,
        pairs: i32,
        repeat: i32,
        k: i32,
        n: i32,
        logical_k: i32,
        logical_n: i32,
        elem_stride: i32,
        x: u64,
        xh: u64,
        yh: u64,
        y: u64,
        stream: *mut c_void,
        warp_layout: i32,
        mapped: i32,
        group_count: i32,
    ) -> i32;
}

pub(super) struct DeviceProjection {
    raw: CudaSlice<u8>,
    su: CudaSlice<u8>,
    sv: CudaSlice<u8>,
    bits: usize,
    codebook: Codebook,
    inputs: usize,
    outputs: usize,
}
impl DeviceProjection {
    fn load(dev: &Dev, p: &Exl3Projection<'_>) -> Result<Self, String> {
        Ok(Self {
            raw: dev.up(p.trellis)?,
            su: dev.up(p.input_scales)?,
            sv: dev.up(p.output_scales)?,
            bits: p.bits,
            codebook: p.codebook,
            inputs: p.inputs,
            outputs: p.outputs,
        })
    }
    fn descriptor(&self, dev: &Dev) -> [u64; 4] {
        [
            dptr(&self.raw, &dev.st),
            dptr(&self.su, &dev.st),
            dptr(&self.sv, &dev.st),
            self.bits as u64,
        ]
    }
}

fn gate_up_panels_fit(pairs: usize, k: usize, n: usize, x_words: usize, y_words: usize) -> bool {
    let fits = |width: usize, words: usize| {
        width
            .checked_next_multiple_of(128)
            .and_then(|w| words.checked_div(w))
            .is_some_and(|rows| pairs <= rows / 2)
    };
    pairs > 0 && pairs <= 65535 / 2 && fits(k, x_words) && fits(n, y_words)
}

/// A normal row needs all its selected experts. Wave tiles can end at any pair.
/// Keeping at least one whole row also preserves the fused single-token gate/up path.
pub(super) fn pair_capacity(pairs: usize, top: usize, requested: usize) -> usize {
    if requested == 0 {
        pairs
    } else {
        requested.max(top).min(pairs)
    }
}

/// The split mix finishes before expert products start. Its aligned FP64 workspace can
/// then hold one immutable u32 packet on the same stream until every ordered sum completes.
struct CompactDown {
    records: u64,
    folds: std::vec::IntoIter<rank_storage::Flush>,
    next_pair: usize,
}

impl CompactDown {
    fn prepare(
        dev: &Dev,
        dscr: &mut CudaSlice<f64>,
        plan: rank_storage::RankStorage,
    ) -> Result<Self, String> {
        // u32 has weaker alignment than f64, and transmute_mut verifies the size in bytes.
        let mut packet = unsafe { dscr.transmute_mut::<u32>(plan.words.len()) }
            .ok_or("split-mix workspace is too small for compact expert indices")?;
        dev.st
            .memcpy_htod(&plan.words, &mut packet)
            .map_err(|e| format!("upload compact expert indices: {e:?}"))?;
        let (records, _guard) = packet.device_ptr(&dev.st);
        Ok(Self {
            records,
            folds: plan.flushes.into_iter(),
            next_pair: 0,
        })
    }

    fn index_ptr(&self, word: usize) -> u64 {
        self.records + (word * size_of::<u32>()) as u64
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_tile(
        &mut self,
        dev: &Dev,
        pairs: usize,
        dn: u64,
        weights: *const f32,
        mixed: u64,
        top: usize,
        hidden: usize,
    ) -> Result<(), String> {
        self.next_pair += pairs;
        if self
            .folds
            .as_slice()
            .first()
            .is_some_and(|f| f.after_pairs == self.next_pair)
        {
            let fold = self.folds.next().unwrap();
            dev.launched("EXL3 compact expert sum", unsafe {
                ffi::memra_ink2g_sum_indexed(
                    dn as *const f32,
                    weights,
                    mixed as *mut f32,
                    self.index_ptr(fold.record_offset) as *const u32,
                    fold.rows as i32,
                    top as i32,
                    hidden as i32,
                    dev.sp(),
                )
            })?;
            dev.compact_rank_folds.set(dev.compact_rank_folds.get() + 1);
        }
        Ok(())
    }
}

pub(super) struct Scratch {
    pair_capacity: usize,
    mix_tail: Option<ExpertMixTail>,
    x: CudaSlice<f32>,
    y: CudaSlice<f32>,
    planes: CudaSlice<u64>,
    pub(super) shared_upload: Option<CudaSlice<u8>>,
    pub(super) borrowed_decode: Vec<KvPlane>,
}

/// The MLP norm consumes all live mix inputs before routed projections start.
/// Keep the whole first mix plane for ordered expert sums, including earlier tiles.
/// Rotations, gate/up and SwiGLU can use disjoint slices of the remaining two planes.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExpertMixTail {
    gate_up: usize,
    activation: usize,
    rotate_x: usize,
    rotate_y: usize,
    rotation_words: usize,
}

impl ExpertMixTail {
    pub(super) fn new(
        chunk: usize,
        hidden: usize,
        intermediate: usize,
        pairs: usize,
        rotation_rows: usize,
    ) -> Option<Self> {
        let plane = chunk.checked_mul(hidden)?;
        let products = pairs.checked_mul(intermediate)?;
        let rotation_words = hidden
            .max(intermediate)
            .checked_next_multiple_of(128)?
            .checked_mul(rotation_rows)?;
        let activation = plane.checked_add(products.checked_mul(2)?)?;
        let rotate_x = activation.checked_add(products)?;
        let rotate_y = rotate_x.checked_add(rotation_words)?;
        let end = rotate_y.checked_add(rotation_words)?;
        (end <= plane.checked_mul(3)?).then_some(Self {
            gate_up: plane,
            activation,
            rotate_x,
            rotate_y,
            rotation_words,
        })
    }
}

// Routed tiles and dense projections reuse the same two rotation buffers in stream order.
// The head is evaluated in HEAD_ROWS blocks. Plain dense matrices never rotate their inputs.
fn rotation_lengths(
    expert_rows: usize,
    expert_width: usize,
    mut dense: impl Iterator<Item = (usize, usize, usize)>,
) -> Result<[usize; 2], String> {
    let expert = expert_width
        .checked_next_multiple_of(128)
        .and_then(|width| expert_rows.checked_mul(width))
        .ok_or("EXL3 expert rotation scratch overflow")?;
    dense.try_fold([expert; 2], |[x, y], (rows, k, n)| {
        Ok([
            x.max(
                rows.checked_mul(k)
                    .ok_or("EXL3 input rotation scratch overflow")?,
            ),
            y.max(
                rows.checked_mul(n)
                    .ok_or("EXL3 output rotation scratch overflow")?,
            ),
        ])
    })
}

impl Scratch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        dev: &Dev,
        weights: &Exl3TextWeights<'_>,
        chunk: usize,
        expert_width: usize,
        top_k: usize,
        pair_capacity: usize,
        shared_upload_bytes: usize,
        mix_tail: Option<ExpertMixTail>,
    ) -> Result<Self, String> {
        let pairs = chunk
            .checked_mul(top_k)
            .ok_or("too many EXL3 expert rows")?;
        let mut expert_rows = pair_capacity;
        if dev.exl3_decode_gate_up {
            expert_rows =
                expert_rows.max(top_k.checked_mul(2).ok_or("EXL3 decode scratch overflow")?);
        }
        let dense = weights.projections.iter().map(|(name, p)| {
            let rows = if name == UNEMBED {
                chunk.min(HEAD_ROWS)
            } else {
                chunk
            };
            (rows, p.input_scales.len() / 2, p.output_scales.len() / 2)
        });
        let [x, y] = rotation_lengths(
            if mix_tail.is_some() { 0 } else { expert_rows },
            expert_width,
            dense,
        )?;
        Ok(Self {
            pair_capacity,
            mix_tail,
            x: dev.zeros(x)?,
            y: dev.zeros(y)?,
            planes: dev.zeros(pairs * 3 * 4)?,
            shared_upload: (shared_upload_bytes > 0)
                .then(|| dev.zeros(shared_upload_bytes))
                .transpose()?,
            borrowed_decode: Vec::new(),
        })
    }
    pub(super) fn rotation_bytes(&self) -> [usize; 2] {
        [
            self.x.len() * size_of::<f32>(),
            self.y.len() * size_of::<f32>(),
        ]
    }
    pub(super) fn uses_mix_tail(&self) -> bool {
        self.mix_tail.is_some()
    }
    pub(super) fn contains_tile(&self, tile: usize) -> bool {
        (1..=self.pair_capacity).contains(&tile)
    }
    fn ptrs(&mut self, dev: &Dev, rows: usize, k: usize, n: usize) -> Result<(u64, u64), String> {
        if rows > 65535
            || rows.checked_mul(k).is_none_or(|size| size > self.x.len())
            || rows.checked_mul(n).is_none_or(|size| size > self.y.len())
        {
            return Err("EXL3 projection exceeds the reserved work buffers".into());
        }
        Ok((
            dptr_mut(&mut self.x, &dev.st),
            dptr_mut(&mut self.y, &dev.st),
        ))
    }
}

pub(super) struct DenseBf16 {
    data: CudaSlice<u8>,
    descriptors: Option<CudaSlice<u64>>,
}

impl DenseBf16 {
    fn load(dev: &Dev, src: &[u8], inputs: usize) -> Result<Self, String> {
        if dev.exl3_bf16_blocks
            && let Some(encoded) = bf16_blocks::encode(src, inputs)
        {
            let data = dev.up(&encoded.data)?;
            let descriptors = dev.up(&encoded.descriptors)?;
            let saved = src.len() - encoded.data.len() - encoded.descriptors.len() * 8;
            dev.bf16_block_bytes_saved
                .set(dev.bf16_block_bytes_saved.get() + saved);
            return Ok(Self {
                data,
                descriptors: Some(descriptors),
            });
        }
        Ok(Self {
            data: dev.up(src)?,
            descriptors: None,
        })
    }

    pub(super) fn pointers(&self, dev: &Dev) -> (u64, u64) {
        (
            dptr(&self.data, &dev.st),
            self.descriptors.as_ref().map_or(0, |d| dptr(d, &dev.st)),
        )
    }
}

pub(super) enum Matrix {
    Bf16(DenseBf16),
    F16(CudaSlice<u8>),
    F32(CudaSlice<f32>),
    Packed(DeviceProjection),
}
impl Matrix {
    pub(super) fn bf16_ptrs(&self, dev: &Dev) -> Option<(u64, u64)> {
        if let Self::Bf16(w) = self {
            Some(w.pointers(dev))
        } else {
            None
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply(
        &self,
        dev: &Dev,
        scratch: &mut Option<Scratch>,
        x: u64,
        y: u64,
        rows: usize,
        inputs: usize,
        emit: usize,
    ) -> Result<(), String> {
        let (format, weights) = match self {
            Self::Bf16(w) => {
                let (data, blocks) = w.pointers(dev);
                if blocks != 0 {
                    if let Some(method) = dev.small_bf16_plan.method(rows, inputs, emit) {
                        return method.project(dev, x, data, blocks, y, rows, inputs, emit);
                    }
                    if (2..=8).contains(&rows)
                        && (16..=6144).contains(&inputs)
                        && inputs.is_multiple_of(16)
                    {
                        return super::small_bf16::SmallBf16Method::SharedWeights
                            .project(dev, x, data, blocks, y, rows, inputs, emit);
                    }
                    return dev.launched("memra_ink2g_bf16_block_matrix", unsafe {
                        ffi::memra_ink2g_bf16_block_matrix(
                            x as *const f32,
                            data as *const c_void,
                            blocks as *const c_void,
                            y as *mut f32,
                            rows as i32,
                            emit as i32,
                            inputs as i32,
                            dev.sp(),
                        )
                    });
                }
                (FMT_BF16, data)
            }
            Self::F16(w) => {
                return dev.launched("memra_ink2g_f16_matrix", unsafe {
                    ffi::memra_ink2g_f16_matrix(
                        x as *const f32,
                        dptr(w, &dev.st) as *const u16,
                        y as *mut f32,
                        rows as i32,
                        emit as i32,
                        inputs as i32,
                        dev.sp(),
                    )
                });
            }
            Self::F32(w) => (3, dptr(w, &dev.st)),
            Self::Packed(w) => {
                if inputs != w.inputs || emit > w.outputs {
                    return Err("EXL3 matrix differs from the requested projection geometry".into());
                }
                let k = w.su.len() / 2;
                let n = w.sv.len() / 2;
                let (xh, yh) = scratch
                    .as_mut()
                    .ok_or("missing EXL3 work buffers")?
                    .ptrs(dev, rows, k, n)?;
                let [raw, su, sv, bits] = w.descriptor(dev);
                dev.launches.set(dev.launches.get() + 2);
                return dev.launched("EXL3 projection", unsafe {
                    memra_exl3_apply_rows(
                        w.codebook.marker().1,
                        bits as i32,
                        rows as i32,
                        k as i32,
                        n as i32,
                        inputs as i32,
                        emit as i32,
                        emit as i32,
                        1,
                        raw,
                        su,
                        sv,
                        x,
                        xh,
                        yh,
                        y,
                        dev.sp(),
                        i32::from(dev.exl3_options.warp_layout),
                        i32::from(dev.exl3_grouped_rows),
                    )
                });
            }
        };
        dev.launched("memra_ink2g_gemm", unsafe {
            ffi::memra_ink2g_gemm(
                x as *const c_void,
                inputs as i64,
                weights as *const c_void,
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
                1.0,
                format,
                0,
                std::ptr::null(),
                0,
                1,
                i32::from(rows == 1),
                y as *mut c_void,
                emit as i64,
                rows as i32,
                emit as i32,
                inputs as i32,
                dev.sp(),
            )
        })
    }
}

pub(super) enum ExpertPlacement {
    Layers(Vec<usize>),
    Shards(ExpertShards),
}

pub(super) struct ExpertShards {
    ids: Vec<Vec<u32>>,
    fixed_bytes: Vec<usize>,
    shared_bytes: usize,
    decode_cache_slots: Vec<usize>,
    decode_seed_ids: Option<Vec<Vec<u32>>>,
    transition_hints: Option<Vec<Arc<decode_transitions::TransitionHints>>>,
    decode_slot_bytes: Vec<usize>,
    borrowed_slots: Vec<Vec<usize>>,
}

impl ExpertShards {
    fn new(
        ids: Vec<Vec<u32>>,
        sizes: &[Vec<usize>],
        top: usize,
        budget: usize,
        decode_slots: Vec<usize>,
    ) -> Result<Self, String> {
        if decode_slots.len() != ids.len() {
            return Err("decode cache slots must cover every layer".into());
        }
        if ids.len() != sizes.len() || sizes.is_empty() || top == 0 {
            return Err(
                "expert sharding must cover each physical layer and a positive routing width"
                    .into(),
            );
        }
        let mut fixed_bytes = Vec::with_capacity(ids.len());
        let mut largest_host = 0;
        let mut slot_bytes = Vec::with_capacity(ids.len());
        let mut decode_cache_bytes: usize = 0;
        for (layer, (resident, bank)) in ids.iter().zip(sizes).enumerate() {
            if bank.len() < top || bank.iter().any(|n| *n == 0 || !n.is_multiple_of(4)) {
                return Err(format!("invalid EXL3 storage geometry in layer {layer}"));
            }
            let mut seen = vec![false; bank.len()];
            let mut total: usize = 0;
            for &id in resident {
                let index = id as usize;
                let slot = seen
                    .get_mut(index)
                    .ok_or_else(|| format!("expert {id} outside layer {layer}"))?;
                if std::mem::replace(slot, true) {
                    return Err(format!("duplicate expert {id} in layer {layer}"));
                }
                total = total
                    .checked_add(bank[index])
                    .ok_or("resident expert bytes overflow")?;
            }
            let largest = bank
                .iter()
                .zip(&seen)
                .filter_map(|(&n, &fixed)| (!fixed).then_some(n))
                .max()
                .unwrap_or(0);
            if decode_slots[layer] > bank.len() - resident.len() {
                return Err(format!("too many decode cache slots in layer {layer}"));
            }
            decode_cache_bytes = decode_cache_bytes
                .checked_add(
                    largest
                        .checked_mul(decode_slots[layer])
                        .ok_or("decode slot size overflow")?,
                )
                .ok_or("decode cache size overflow")?;
            slot_bytes.push(largest);
            if resident.len() == bank.len() {
                let table = bank
                    .len()
                    .checked_mul(12 * size_of::<u64>())
                    .ok_or("resident descriptor size overflow")?;
                total = total
                    .checked_add(table)
                    .ok_or("resident expert bytes overflow")?;
            } else {
                largest_host = largest_host.max(largest);
            }
            fixed_bytes.push(total);
        }
        let shared_bytes = largest_host
            .checked_mul(top)
            .ok_or("EXL3 shared upload size overflow")?;
        let needed = fixed_bytes
            .iter()
            .try_fold(
                shared_bytes
                    .checked_add(decode_cache_bytes)
                    .ok_or("EXL3 shard budget overflow")?,
                |a, &b| a.checked_add(b),
            )
            .ok_or("EXL3 shard budget overflow")?;
        if needed > budget {
            return Err(format!(
                "EXL3 residency plus shared upload needs {needed} bytes, budget is {budget}"
            ));
        }
        Ok(Self {
            ids,
            fixed_bytes,
            shared_bytes,
            decode_cache_slots: decode_slots,
            decode_seed_ids: None,
            transition_hints: None,
            decode_slot_bytes: slot_bytes,
            borrowed_slots: Vec::new(),
        })
    }
}

pub(super) enum Source<'a, 's> {
    Original(&'s Ckpt),
    Exl3(&'a Exl3TextWeights<'a>, usize, ExpertPlacement),
}
impl<'a> Source<'a, '_> {
    pub(super) fn exl3(weights: &'a Exl3TextWeights<'a>, budget: usize) -> Result<Self, String> {
        let layers = weights.experts.len();
        if layers == 0 {
            return Err("empty EXL3 expert bank".into());
        }
        let Some(path) = std::env::var_os("MEMRA_INKLING_EXL3_LAYER_CACHE_FILE") else {
            return Ok(Self::Exl3(
                weights,
                budget,
                ExpertPlacement::Layers(vec![budget / layers; layers]),
            ));
        };
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("reading EXL3 layer cache sizes from {path:?}: {e}"))?;
        let mut value: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| format!("invalid EXL3 expert placement: {e}"))?;
        if let Some(object) = value.as_object_mut() {
            let ids = object
                .remove("device_resident_ids")
                .ok_or("missing EXL3 device_resident_ids")?;
            let ids: Vec<Vec<u32>> = serde_json::from_value(ids)
                .map_err(|e| format!("invalid EXL3 resident IDs: {e}"))?;
            let sizes = weights
                .experts
                .iter()
                .map(|bank| bank.iter().map(self::bytes).collect())
                .collect::<Vec<_>>();
            let top = weights.text_plan.layers.iter().try_fold(
                0,
                |max_top, layer| -> Result<usize, String> {
                    Ok(max_top.max(moe_of(layer)?.experts_per_token as usize))
                },
            )?;
            let decode_slots = object
                .remove("decode_cache_slots")
                .map(serde_json::from_value::<Vec<usize>>)
                .transpose()
                .map_err(|e| format!("invalid EXL3 decode cache slots: {e}"))?
                .unwrap_or_else(|| vec![0; layers]);
            let mut shards = ExpertShards::new(ids, &sizes, top, budget, decode_slots)?;
            if let Some(raw) = object.remove("decode_transition_hints") {
                let serde_json::Value::Object(mut fields) = raw else {
                    return Err("invalid decode transition object".into());
                };
                let gain = fields
                    .remove("gain")
                    .and_then(|g| g.as_u64())
                    .and_then(|g| u8::try_from(g).ok())
                    .ok_or("missing decode transition gain")?;
                let input = fields
                    .remove("layers")
                    .ok_or("missing decode transition layers")?;
                if !fields.is_empty() {
                    return Err("unknown decode transition table field".into());
                }
                let rows: Vec<Vec<[u32; 8]>> = serde_json::from_value(input)
                    .map_err(|e| format!("invalid decode transition rows: {e}"))?;
                if rows.len() != layers {
                    return Err("decode transition tables must cover each physical layer".into());
                }
                shards.transition_hints = Some(
                    rows.into_iter()
                        .zip(&sizes)
                        .map(|(table, bank)| {
                            decode_transitions::TransitionHints::new(table, gain, bank.len())
                                .map(Arc::new)
                        })
                        .collect::<Result<_, _>>()?,
                );
            }
            if let Some(raw) = object.remove("decode_cache_seed_ids") {
                let seeds: Vec<Vec<u32>> = serde_json::from_value(raw)
                    .map_err(|e| format!("invalid EXL3 decode seeds: {e}"))?;
                if seeds.len() != layers {
                    return Err("decode seeds must cover every layer".into());
                }
                for (l, row) in seeds.iter().enumerate() {
                    decode_slots::validate_seeds(
                        row,
                        &shards.ids[l],
                        shards.decode_cache_slots[l],
                        sizes[l].len(),
                    )
                    .map_err(|e| format!("EXL3 decode seed layer {l}: {e}"))?;
                }
                shards.decode_seed_ids = Some(seeds);
            }
            if let Some(raw) = object.remove("borrowed_decode_cache_slots") {
                shards.borrowed_slots = serde_json::from_value(raw)
                    .map_err(|e| format!("invalid borrowed EXL3 slot counts: {e}"))?;
            }
            return Ok(Self::Exl3(weights, budget, ExpertPlacement::Shards(shards)));
        }
        let sizes: Vec<usize> = serde_json::from_value(value)
            .map_err(|e| format!("invalid EXL3 layer cache sizes: {e}"))?;
        if sizes.len() != layers || sizes.contains(&0) {
            return Err(format!(
                "expected {layers} positive physical-layer cache sizes"
            ));
        }
        let total = sizes
            .iter()
            .try_fold(0usize, |sum, &n| sum.checked_add(n))
            .ok_or("EXL3 layer cache size sum overflow")?;
        if total > budget {
            return Err(format!(
                "layer cache sizes total {total} bytes, exceeding requested {budget}"
            ));
        }
        Ok(Self::Exl3(weights, total, ExpertPlacement::Layers(sizes)))
    }
    pub(super) fn budget(&self) -> usize {
        match self {
            Self::Original(_) => 0,
            Self::Exl3(_, b, _) => *b,
        }
    }
    pub(super) fn shared_upload_bytes(&self) -> usize {
        match self {
            Self::Exl3(_, _, ExpertPlacement::Shards(shards)) => shards.shared_bytes,
            _ => 0,
        }
    }
    pub(super) fn borrowed_tiers(&self, page: Option<usize>) -> Result<Vec<DecodeTier>, String> {
        let Self::Exl3(weights, _, ExpertPlacement::Shards(plan)) = self else {
            return Ok(Vec::new());
        };
        let cold: Vec<_> = weights
            .experts
            .iter()
            .zip(&plan.ids)
            .map(|(bank, ids)| bank.len() - ids.len())
            .collect();
        DecodeTier::plan(
            &plan.borrowed_slots,
            &plan.decode_cache_slots,
            &plan.decode_slot_bytes,
            &cold,
            page,
        )
    }
    pub(super) fn sharded(&self) -> bool {
        matches!(self, Self::Exl3(_, _, ExpertPlacement::Shards(_)))
    }
    pub(super) fn packed(&self) -> bool {
        matches!(self, Self::Exl3(..))
    }
    fn plain(&self, name: &str, shape: &[usize]) -> Result<(&str, &[u8]), String> {
        match self {
            Self::Original(ck) => ck.shaped(name, &["BF16", "F32"], shape),
            Self::Exl3(ck, ..) => {
                let (info, bytes) = ck
                    .plain
                    .get(name)
                    .ok_or_else(|| format!("missing EXL3 plain tensor {name}"))?;
                if !info
                    .shape
                    .iter()
                    .copied()
                    .eq(shape.iter().map(|n| *n as u64))
                {
                    return Err(format!("{name}: plain tensor shape differs"));
                }
                Ok((&info.dtype, bytes))
            }
        }
    }
    pub(super) fn f32s(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let (dtype, b) = self.plain(name, shape)?;
        match dtype {
            "BF16" => Ok(bf16_to_f32(b)),
            "F32" => Ok(le_f32(b)),
            "F16" => Ok(b
                .chunks_exact(2)
                .map(|v| memra_gguf::dequant::fp16_to_f32(u16::from_le_bytes([v[0], v[1]])))
                .collect()),
            _ => Err(format!("{name}: unsupported plain tensor dtype {dtype}")),
        }
    }
    pub(super) fn f32_dev(
        &self,
        dev: &Dev,
        name: &str,
        shape: &[usize],
    ) -> Result<CudaSlice<f32>, String> {
        dev.up(&self.f32s(name, shape)?)
    }
    pub(super) fn bf16(
        &self,
        dev: &Dev,
        name: &str,
        shape: &[usize],
    ) -> Result<CudaSlice<u8>, String> {
        let (dtype, b) = self.plain(name, shape)?;
        if dtype != "BF16" {
            return Err(format!(
                "{name}: this operation requires BF16, found {dtype}"
            ));
        }
        dev.up(b)
    }
    pub(super) fn embedding(
        &self,
        dev: &Dev,
        name: &str,
        shape: &[usize; 2],
    ) -> Result<DenseBf16, String> {
        let (dtype, bytes) = self.plain(name, shape)?;
        if dtype != "BF16" {
            return Err(format!("{name}: embedding requires BF16, found {dtype}"));
        }
        DenseBf16::load(dev, bytes, shape[1])
    }
    pub(super) fn host_router(
        &self,
        name: &str,
        experts: usize,
        hidden: usize,
    ) -> host_router::Matrix<'a> {
        let raw = match self {
            Self::Exl3(ck, ..)
                if (experts, hidden) == (384, 4608) && !ck.projections.contains_key(name) =>
            {
                ck.plain
                    .get(name)
                    .filter(|(info, _)| {
                        info.dtype == "BF16" && info.shape.as_slice() == [384, 4608]
                    })
                    .map(|(_, raw)| *raw)
            }
            _ => None,
        };
        host_router::Matrix::new(raw)
    }

    pub(super) fn matrix(&self, dev: &Dev, name: &str, shape: &[usize]) -> Result<Matrix, String> {
        if let Self::Exl3(ck, ..) = self
            && let Some(p) = ck.projections.get(name)
        {
            if shape != [p.outputs, p.inputs] {
                return Err(format!("{name}: packed tensor shape differs"));
            }
            return Ok(Matrix::Packed(DeviceProjection::load(dev, p)?));
        }
        let (dtype, b) = self.plain(name, shape)?;
        if dtype == "BF16" {
            Ok(Matrix::Bf16(DenseBf16::load(
                dev,
                b,
                shape.get(1).copied().unwrap_or(0),
            )?))
        } else if dtype == "F16"
            && dev.exl3_plain_f16
            && matches!(shape, [_, k] if (16..=32768).contains(k) && k.is_multiple_of(16))
        {
            Ok(Matrix::F16(dev.up(b)?))
        } else {
            Ok(Matrix::F32(self.f32_dev(dev, name, shape)?))
        }
    }
    pub(super) fn experts(
        &self,
        dev: &Dev,
        p: usize,
        format: ExpertWeightFormat,
        experts: usize,
        width: usize,
        hidden: usize,
    ) -> Result<LayerExperts<'a>, String> {
        let prefix = format!("model.llm.layers.{p}.mlp.experts");
        match self {
            Self::Original(ck) => Ok(LayerExperts::Original(
                Bank::load(
                    ck,
                    dev,
                    &format!("{prefix}.w13_weight"),
                    format,
                    experts,
                    2 * width,
                    hidden,
                )?,
                Bank::load(
                    ck,
                    dev,
                    &format!("{prefix}.w2_weight"),
                    format,
                    experts,
                    hidden,
                    width,
                )?,
            )),
            Self::Exl3(ck, _, placement) => {
                let host = ck.experts.get(p).ok_or("missing EXL3 expert layer")?;
                if host.len() != experts {
                    return Err("EXL3 expert count differs".into());
                }
                let (capacity, fixed_ids, coalesced) = match placement {
                    ExpertPlacement::Layers(sizes) => {
                        (sizes[p], None, dev.exl3_options.contiguous_uploads)
                    }
                    ExpertPlacement::Shards(plan) => {
                        (plan.fixed_bytes[p], Some(plan.ids[p].clone()), false)
                    }
                };
                let mut cache = Cache::new(
                    host,
                    capacity,
                    coalesced,
                    fixed_ids,
                    dev.exl3_options.reuse_staged_prefill || dev.exl3_options.host_gpu_expert_waves,
                )?;
                if let ExpertPlacement::Shards(plan) = placement {
                    cache.decode_slot_geometry =
                        (plan.decode_cache_slots[p], plan.decode_slot_bytes[p]);
                    if let Some(seeds) = &plan.decode_seed_ids {
                        cache.decode_seed_ids = seeds[p].clone();
                    }
                    if let Some(hints) = &plan.transition_hints {
                        cache.transition_hints = Some(Arc::clone(&hints[p]));
                    }
                }
                Ok(LayerExperts::Paged(cache))
            }
        }
    }
}

#[allow(clippy::large_enum_variant)]
pub(super) enum LayerExperts<'a> {
    Original(Bank, Bank),
    Paged(Cache<'a>),
}

struct LinearUpload<'a> {
    ranges: &'a [&'a [u8]],
    offsets: [[usize; 3]; 3],
}

#[cfg(feature = "inkling-host-experts")]
pub(super) fn gather_sources<'a>(expert: &'a Exl3Expert<'a>) -> Option<&'a [&'a [u8]]> {
    let size = bytes(expert);
    LinearUpload::select(expert, true, true, Some(size))
        .filter(|u| u.bytes() == size)
        .map(|u| u.ranges)
}

impl<'a> LinearUpload<'a> {
    fn select(
        host: &'a Exl3Expert<'a>,
        direct: bool,
        segmented: bool,
        exact: Option<usize>,
    ) -> Option<Self> {
        let (ranges, offsets) = host.upload_parts(direct, segmented, exact)?;
        Some(Self { ranges, offsets })
    }

    fn bytes(&self) -> usize {
        self.ranges.iter().map(|s| s.len()).sum()
    }

    fn descriptors(&self, host: &Exl3Expert<'_>, base: u64) -> [u64; 12] {
        let mut result = [0; 12];
        for (part, (fields, plane)) in self.offsets.iter().zip(planes(host)).enumerate() {
            for (field, &offset) in fields.iter().enumerate() {
                result[part * 4 + field] = base + offset as u64;
            }
            result[part * 4 + 3] = plane.bits as u64;
        }
        result
    }

    fn copy(
        &self,
        stream: &Arc<CudaStream>,
        buffer: &mut CudaViewMut<'_, u8>,
        mut start: usize,
        use_ram_cache: bool,
    ) -> Result<(), String> {
        #[cfg(not(feature = "inkling-host-experts"))]
        let _ = use_ram_cache;
        #[cfg(feature = "inkling-host-experts")]
        if use_ram_cache && let Some(contig) = wave_gather::cached_contiguous(self.ranges) {
            let end = start
                .checked_add(contig.len())
                .ok_or("EXL3 upload offset overflow")?;
            let mut target = buffer
                .try_slice_mut(start..end)
                .ok_or("EXL3 upload exceeds its buffer")?;
            stream
                .memcpy_htod(contig, &mut target)
                .map_err(|e| format!("EXL3 upload contiguous: {e:?}"))?;
            return Ok(());
        }
        for &source in self.ranges {
            let end = start
                .checked_add(source.len())
                .ok_or("EXL3 upload offset overflow")?;
            let mut target = buffer
                .try_slice_mut(start..end)
                .ok_or("EXL3 upload exceeds its buffer")?;
            #[cfg(feature = "inkling-host-experts")]
            let cached = if use_ram_cache {
                wave_gather::cached_span(source)
            } else {
                None
            };
            #[cfg(feature = "inkling-host-experts")]
            let (source, pageable) = (cached.unwrap_or(source), cached.is_none());
            stream
                .memcpy_htod(source, &mut target)
                .map_err(|e| format!("EXL3 upload: {e:?}"))?;
            #[cfg(feature = "inkling-host-experts")]
            if pageable {
                wave_gather::release_span(source);
            }
            start = end;
        }
        Ok(())
    }

    fn load(&self, dev: &Dev) -> Result<CudaSlice<u8>, String> {
        if let [single] = self.ranges {
            let up = dev.up(single);
            #[cfg(feature = "inkling-host-experts")]
            {
                let _ = dev.st.synchronize();
                wave_gather::release_span(single);
            }
            return up;
        }
        let size = self.bytes();
        // Each byte is written in order on dev.st before the caller receives a descriptor.
        let mut buffer =
            unsafe { dev.st.alloc::<u8>(size) }.map_err(|e| format!("EXL3 allocation: {e:?}"))?;
        self.copy(&dev.st, &mut buffer.as_view_mut(), 0, false)?;
        dev.allocated.set(dev.allocated.get() + size);
        Ok(buffer)
    }
}

#[allow(clippy::large_enum_variant)]
enum ExpertStorage {
    Separate([DeviceProjection; 3]),
    Contiguous {
        buffer: CudaSlice<u8>,
        offsets: [[usize; 3]; 3],
        bits: [usize; 3],
    },
}
impl ExpertStorage {
    fn can_reload(&self, host: &Exl3Expert<'_>, linear: Option<&LinearUpload<'_>>) -> bool {
        match (self, linear) {
            (Self::Contiguous { buffer, .. }, Some(upload)) => buffer.len() == upload.bytes(),
            (Self::Separate(device), None) => device.iter().zip(planes(host)).all(|(d, p)| {
                d.bits == p.bits
                    && d.codebook == p.codebook
                    && d.inputs == p.inputs
                    && d.outputs == p.outputs
                    && d.raw.len() == p.trellis.len()
                    && d.su.len() == p.input_scales.len()
                    && d.sv.len() == p.output_scales.len()
            }),
            _ => false,
        }
    }
    /// The removed entry has no live descriptor in the protected group. All previous
    /// kernels and replacement copies use the same CUDA stream, preserving read order.
    fn reload(
        &mut self,
        dev: &Dev,
        host: &Exl3Expert<'_>,
        linear: Option<&LinearUpload<'_>>,
    ) -> Result<(), String> {
        match self {
            Self::Separate(device) => {
                for (d, p) in device.iter_mut().zip(planes(host)) {
                    dev.put(p.trellis, &mut d.raw)?;
                    dev.put(p.input_scales, &mut d.su)?;
                    dev.put(p.output_scales, &mut d.sv)?;
                }
            }
            Self::Contiguous {
                buffer,
                offsets,
                bits,
            } => {
                let upload = linear.ok_or("missing replacement EXL3 source ranges")?;
                upload.copy(&dev.st, &mut buffer.as_view_mut(), 0, false)?;
                *offsets = upload.offsets;
                *bits = planes(host).map(|p| p.bits);
            }
        }
        Ok(())
    }
    fn descriptors(&self, dev: &Dev) -> [[u64; 4]; 3] {
        match self {
            Self::Separate(p) => std::array::from_fn(|i| p[i].descriptor(dev)),
            Self::Contiguous {
                buffer,
                offsets,
                bits,
            } => {
                let base = dptr(buffer, &dev.st);
                std::array::from_fn(|i| {
                    [
                        base + offsets[i][0] as u64,
                        base + offsets[i][1] as u64,
                        base + offsets[i][2] as u64,
                        bits[i] as u64,
                    ]
                })
            }
        }
    }
}
struct Resident {
    storage: ExpertStorage,
    used: u64,
    bytes: usize,
}
struct DecodeSlab {
    visits: Option<super::decode_visits::VisitRetention>,
    slots: decode_slots::Slots,
    pointers: Vec<[u64; 12]>,
    buffer: Option<CudaSlice<u8>>,
    base_slots: usize,
    extra: Vec<(usize, usize)>,
    stride: usize,
}

#[derive(Default)]
struct DeferredRetained {
    fills: Vec<(u32, usize)>,
    ownership: Option<(
        decode_slots::Slots,
        Option<super::decode_visits::VisitRetention>,
    )>,
}
impl DecodeSlab {
    fn target<'s>(
        &'s mut self,
        slot: usize,
        tiers: &'s mut [KvPlane],
    ) -> (CudaViewMut<'s, u8>, usize) {
        if slot < self.base_slots {
            return (
                self.buffer
                    .as_mut()
                    .expect("allocated fixed slots")
                    .as_view_mut(),
                slot * self.stride,
            );
        }
        let (tier, offset) = self.extra[slot - self.base_slots];
        (tiers[tier].as_view_mut(), offset)
    }
}

/// Each tier is one VMM allocation shared by the physical layers. Counts include all lower tiers.
pub(super) struct DecodeTier {
    pub(super) offsets: Vec<usize>,
    pub(super) counts: Vec<usize>,
    pub(super) payload: usize,
    pub(super) cumulative_physical: usize,
}
impl DecodeTier {
    fn plan(
        tiers: &[Vec<usize>],
        base: &[usize],
        widths: &[usize],
        cold: &[usize],
        page: Option<usize>,
    ) -> Result<Vec<Self>, String> {
        let mut result = Vec::new();
        let mut previous = base;
        let mut cumulative = 0usize;
        for counts in tiers {
            let page = page
                .filter(|p| *p > 0)
                .ok_or("borrowed decode slots require on-demand full KV")?;
            if counts.len() != base.len() {
                return Err("borrowed decode counts must cover each physical layer".into());
            }
            let mut offsets = Vec::with_capacity(counts.len());
            let mut payload = 0usize;
            for (i, &count) in counts.iter().enumerate() {
                if count < previous[i] || count > cold[i] {
                    return Err(format!("invalid borrowed cache progression at layer {i}"));
                }
                offsets.push(payload);
                payload = (count - previous[i])
                    .checked_mul(widths[i])
                    .and_then(|n| payload.checked_add(n))
                    .ok_or("borrowed cache payload overflow")?;
            }
            if payload == 0 {
                return Err("empty borrowed decode tier".into());
            }
            cumulative = payload
                .div_ceil(page)
                .checked_mul(page)
                .and_then(|n| cumulative.checked_add(n))
                .ok_or("borrowed cache reservation overflow")?;
            result.push(Self {
                offsets,
                counts: counts.clone(),
                payload,
                cumulative_physical: cumulative,
            });
            previous = counts;
        }
        Ok(result)
    }
}

#[test]
fn borrowed_decode_tiers_price_page_padding_and_reject_overlapping_slots() {
    let counts = vec![vec![2, 1], vec![3, 2]];
    let plan = DecodeTier::plan(&counts, &[1, 0], &[12, 20], &[3, 4], Some(64)).unwrap();
    assert_eq!(
        (
            plan[1].offsets.as_slice(),
            plan[1].payload,
            plan[1].cumulative_physical
        ),
        (&[0, 12][..], 32, 128)
    );
    for bad in [
        vec![vec![0, 1]],
        vec![vec![1, 5]],
        vec![vec![1, 0]],
        vec![vec![2]],
    ] {
        assert!(DecodeTier::plan(&bad, &[1, 0], &[12, 20], &[3, 4], Some(64)).is_err());
    }
    assert!(DecodeTier::plan(&counts, &[1, 0], &[12, 20], &[3, 4], None).is_err());
}
struct PrefillSlab {
    host_sizes: Vec<usize>,
    slot_bytes: usize,
}

pub(super) struct QuartetBank {
    bytes: usize,
    staged: HashMap<u32, (usize, usize, [u64; 12])>,
}
pub(super) struct Cache<'a> {
    host_priority: Vec<u32>,
    planner_costs: Option<(bool, Vec<host_chunk_plan::ExpertCost>)>,
    fixed_ids: Option<Vec<u32>>,
    prefill_slab: Option<PrefillSlab>,
    decode_slot_geometry: (usize, usize),
    decode_seed_ids: Vec<u32>,
    pub(super) transition_hints: Option<Arc<decode_transitions::TransitionHints>>,
    decode_slab: Option<DecodeSlab>,
    codebook: Codebook,
    host: &'a [Exl3Expert<'a>],
    entries: HashMap<u32, Resident>,
    capacity: usize,
    load_capacity: usize,
    recycle_evictions: bool,
    used: usize,
    max_expert: usize,
    clock: u64,
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) copied: u64,
    pub(super) upload_calls: u64,
    pub(super) miss_allocations: u64,
    pub(super) miss_reuses: u64,
    coalesced: bool,
    /// Own the device allocations referenced by a bulk-loaded resident descriptor table.
    resident_buffers: Vec<CudaSlice<u8>>,
    pub(super) table: Option<CudaSlice<u64>>,
    /// Whole-bank descriptors for decode: resident experts in VRAM, the rest read in place from
    /// pinned host copies (zero copy), so routing never leaves the device.
    pub(super) zc_table: Option<CudaSlice<u64>>,
    zc_active: bool,
}
fn planes<'a>(e: &'a Exl3Expert<'a>) -> [&'a Exl3Projection<'a>; 3] {
    [&e.gate, &e.up, &e.down]
}
pub(super) fn bytes(e: &Exl3Expert<'_>) -> usize {
    planes(e)
        .iter()
        .map(|p| p.trellis.len() + p.input_scales.len() + p.output_scales.len())
        .sum()
}
impl<'a> Cache<'a> {
    #[cfg(feature = "inkling-host-experts")]
    pub(super) fn install_zero_copy_table(&mut self, dev: &Dev) -> Result<usize, String> {
        let n = self.host.len();
        let mut table = vec![0u64; n * 12];
        let mut in_host = 0;
        for id in 0..n {
            let words: [u64; 12] = if let Some(entry) = self.entries.get(&(id as u32)) {
                let d = entry.storage.descriptors(dev);
                let mut w = [0u64; 12];
                w.copy_from_slice(d.as_flattened());
                w
            } else {
                let host = &self.host[id];
                let size = bytes(host);
                let linear = LinearUpload::select(host, true, true, Some(size))
                    .filter(|u| u.bytes() == size)
                    .ok_or("zero-copy expert has no linear upload")?;
                let pinned = match wave_gather::cached_contiguous(linear.ranges) {
                    Some(p) => p,
                    None => {
                        // Outside the pin budget: give this expert its own pinned copy now.
                        wave_gather::preload_expert(linear.ranges)
                            .ok_or("pinned allocation failed for a zero-copy expert")?;
                        wave_gather::cached_contiguous(linear.ranges).ok_or_else(|| {
                            format!("expert {id} has no pinned host copy for zero-copy decode")
                        })?
                    }
                };
                in_host += 1;
                linear.descriptors(host, pinned.as_ptr() as u64)
            };
            table[id * 12..id * 12 + 12].copy_from_slice(&words);
        }
        self.zc_table = Some(dev.up(&table)?);
        Ok(in_host)
    }

    #[cfg(feature = "inkling-host-experts")]
    pub(super) fn registration_costs(&self) -> Result<Vec<u32>, String> {
        let ids = self
            .fixed_ids
            .as_ref()
            .ok_or("expert registration requires fixed physical placement")?;
        let mut costs = self
            .host
            .iter()
            .map(|e| {
                u32::try_from(bytes(e)).map_err(|_| "expert registration size overflow".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        for &id in ids {
            *costs
                .get_mut(id as usize)
                .ok_or("invalid resident expert id")? = 0;
        }
        Ok(costs)
    }
    fn new(
        host: &'a [Exl3Expert<'a>],
        capacity: usize,
        coalesced: bool,
        fixed_ids: Option<Vec<u32>>,
        plan_staged_uploads: bool,
    ) -> Result<Self, String> {
        let codebook = host.first().ok_or("empty EXL3 expert layer")?.gate.codebook;
        if host.iter().flat_map(planes).any(|p| p.codebook != codebook) {
            return Err("one routed EXL3 layer must use a common codebook".into());
        }
        let max_expert = host
            .iter()
            .map(|e| {
                if coalesced {
                    e.upload_span.map_or_else(|| bytes(e), |s| s.bytes.len())
                } else {
                    bytes(e)
                }
            })
            .max()
            .ok_or("empty EXL3 expert layer")?;
        let mut prefill_slab = None;
        if plan_staged_uploads
            && let Some(ids) = &fixed_ids
            && ids.len() < host.len()
        {
            let mut host_sizes: Vec<_> = host.iter().map(bytes).collect();
            for &id in ids {
                *host_sizes
                    .get_mut(id as usize)
                    .ok_or("fixed expert out of range")? = 0;
            }
            let slot_bytes = host_sizes.iter().max().unwrap().next_multiple_of(4);
            if slot_bytes > 0 {
                prefill_slab = Some(PrefillSlab {
                    host_sizes,
                    slot_bytes,
                });
            }
        }
        Ok(Self {
            host_priority: Vec::new(),
            planner_costs: None,
            fixed_ids,
            prefill_slab,
            decode_slot_geometry: (0, 0),
            decode_seed_ids: Vec::new(),
            transition_hints: None,
            decode_slab: None,
            codebook,
            host,
            entries: HashMap::new(),
            capacity,
            load_capacity: capacity,
            recycle_evictions: false,
            used: 0,
            max_expert,
            clock: 0,
            hits: 0,
            misses: 0,
            copied: 0,
            upload_calls: 0,
            miss_allocations: 0,
            miss_reuses: 0,
            coalesced,
            resident_buffers: Vec::new(),
            table: None,
            zc_table: None,
            zc_active: false,
        })
    }
    /// Include the device descriptor table in the same expert-cache budget as the payload.
    pub(super) fn resident_bytes(&self) -> usize {
        self.host
            .iter()
            .map(|expert| self.upload_size(expert))
            .sum::<usize>()
            + self.host.len() * 12 * size_of::<u64>()
    }
    pub(super) fn unfilled_bytes(&self) -> usize {
        if self.table.is_some() {
            0
        } else {
            self.load_capacity.saturating_sub(self.used)
        }
    }
    pub(super) fn validate_trial_limit(&self, limit: usize, top: usize) -> Result<(), String> {
        if self.fixed_ids.is_some() {
            return Err("cache trial requires a dynamic EXL3 placement".into());
        }
        if self.table.is_some() {
            if limit != self.load_capacity {
                return Err("cache trial cannot resize a resident bank".into());
            }
        } else if limit > self.load_capacity || limit / self.max_expert < top {
            return Err("cache trial limit outside the admitted routed-bank range".into());
        }
        Ok(())
    }
    pub(super) fn reset_trial_limit(&mut self, limit: usize, recycle_evictions: bool) {
        if self.table.is_none() {
            self.entries.clear();
            self.used = 0;
            self.clock = 0;
            self.capacity = limit;
            self.recycle_evictions = recycle_evictions;
        }
    }
    fn upload_size(&self, expert: &Exl3Expert<'_>) -> usize {
        expert
            .upload_span
            .filter(|_| self.coalesced)
            .map_or_else(|| bytes(expert), |span| span.bytes.len())
    }
    pub(super) fn preload(
        &mut self,
        dev: &Dev,
        whole_bank_fits: bool,
        model: Option<&StModel>,
    ) -> Result<(), String> {
        if let Some(ids) = self.fixed_ids.take() {
            // Only complete banks keep an indexed device table. Split banks keep permanent
            // allocations and select their descriptors on the host for each routed token.
            let descriptors = self.descriptors(dev, &ids)?;
            if ids.len() == self.host.len() {
                let mut table = vec![0; ids.len() * 12];
                for (&id, desc) in ids.iter().zip(descriptors.chunks_exact(12)) {
                    table[id as usize * 12..id as usize * 12 + 12].copy_from_slice(desc);
                }
                self.table = Some(dev.up(&table)?);
            }
            self.fixed_ids = Some(ids);
            let (count, stride) = self.decode_slot_geometry;
            if count > 0 {
                // Allocate after KV admission, from the additional budget charged by ExpertShards.
                let mut slots = decode_slots::Slots::new(count);
                let mut pointers = vec![[0; 12]; count];
                let mut buffer =
                    dev.zeros(count.checked_mul(stride).ok_or("decode cache overflow")?)?;
                let seeds = self.decode_seed_ids.clone();
                slots.preload(&seeds, |id, slot| {
                    let (desc, end) = self.stage_expert_view(
                        dev,
                        &dev.st,
                        id,
                        &mut buffer.as_view_mut(),
                        slot * stride,
                    )?;
                    if end > (slot + 1) * stride {
                        return Err("decode seed exceeds its slot".into());
                    }
                    pointers[slot] = desc;
                    Ok(())
                })?;
                self.decode_slab = Some(DecodeSlab {
                    visits: None,
                    slots,
                    pointers,
                    stride,
                    buffer: Some(buffer),
                    base_slots: count,
                    extra: Vec::new(),
                });
            }
            return Ok(());
        }
        let needed = self.resident_bytes();
        if !whole_bank_fits && needed > self.capacity {
            return Ok(());
        }
        self.capacity = needed;
        if let Some(model) = model.filter(|_| self.coalesced)
            && self.preload_mapped(dev, model)?
        {
            return Ok(());
        }
        let ids: Vec<_> = (0..self.host.len() as u32).collect();
        let descriptors = self.descriptors(dev, &ids)?;
        self.table = Some(dev.up(&descriptors)?);
        Ok(())
    }

    fn preload_mapped(&mut self, dev: &Dev, model: &StModel) -> Result<bool, String> {
        const MAX_RANGE: usize = 256 << 20;
        let Some(mut spans) = self
            .host
            .iter()
            .enumerate()
            .map(|(id, expert)| expert.upload_span.map(|span| (id, span)))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(false);
        };
        spans.sort_unstable_by_key(|(_, span)| span.bytes.as_ptr() as usize);
        let mut descriptors = vec![0; spans.len() * 12];
        let mut buffers = Vec::new();
        let mut copied = 0;
        let mut pending = &spans[..];
        while let Some((_, first)) = pending.first() {
            let mut bytes = first.bytes;
            let mut count = 1;
            for (_, next) in &pending[1..] {
                if !bytes.len().is_multiple_of(4)
                    || bytes.len().saturating_add(next.bytes.len()) > MAX_RANGE
                {
                    break;
                }
                let Some(joined) = model.join_exl3_uploads(bytes, next.bytes) else {
                    break;
                };
                bytes = joined;
                count += 1;
            }
            let buffer = dev.up(bytes)?;
            #[cfg(feature = "inkling-host-experts")]
            {
                dev.st
                    .synchronize()
                    .map_err(|e| format!("sync resident upload: {e:?}"))?;
                wave_gather::release_span(bytes);
            }
            let base = dptr(&buffer, &dev.st);
            for &(id, span) in &pending[..count] {
                let offset = span.bytes.as_ptr() as usize - bytes.as_ptr() as usize;
                let projections = planes(&self.host[id]);
                for (part, plane) in projections.into_iter().enumerate() {
                    let at = id * 12 + part * 4;
                    for (i, field) in span.offsets[part].iter().enumerate() {
                        descriptors[at + i] = base + (offset + field) as u64;
                    }
                    descriptors[at + 3] = plane.bits as u64;
                }
            }
            copied += bytes.len();
            buffers.push(buffer);
            pending = &pending[count..];
        }
        let table = dev.up(&descriptors)?;
        self.upload_calls += buffers.len() as u64;
        self.misses += self.host.len() as u64;
        self.copied += copied as u64;
        self.used += copied;
        self.resident_buffers = buffers;
        self.table = Some(table);
        Ok(true)
    }
    /// Decode slot occupancy of this layer: (filled, total); (0, 0) without decode slots.
    pub(super) fn slot_occupancy(&self) -> (usize, usize) {
        self.decode_slab
            .as_ref()
            .map_or((0, 0), |c| c.slots.occupancy())
    }
    /// The experts this layer keeps resident in VRAM for the whole run.
    pub(super) fn fixed_id_list(&self) -> &[u32] {
        self.fixed_ids.as_deref().unwrap_or(&[])
    }
    pub(super) fn fixed_experts(&self) -> usize {
        self.fixed_ids.as_ref().map_or(0, Vec::len)
    }

    fn stage_expert(
        &mut self,
        dev: &Dev,
        id: u32,
        stage: &mut CudaSlice<u8>,
        start: usize,
    ) -> Result<([u64; 12], usize), String> {
        self.stage_expert_view(dev, &dev.st, id, &mut stage.as_view_mut(), start)
    }
    pub(super) fn can_stage_quartet(&self, capacity: usize, top: usize) -> bool {
        let bank = (capacity / 2) & !3;
        self.fixed_ids.is_some()
            && self.table.is_none()
            && self.prefill_slab.as_ref().is_some_and(|slab| {
                slab.slot_bytes > 0 && slab.slot_bytes <= bank && capacity / slab.slot_bytes >= top
            })
    }

    pub(super) fn stage_quartet(
        &mut self,
        dev: &Dev,
        stream: &Arc<CudaStream>,
        ids: &[u32],
        stage: &mut CudaSlice<u8>,
    ) -> Result<QuartetBank, String> {
        let bank = (stage.len() / 2) & !3;
        let sizes = &self
            .prefill_slab
            .as_ref()
            .ok_or("missing quartet expert sizes")?
            .host_sizes;
        let writes = quartet_stage::uploads(ids, sizes, bank, |id| {
            dev.exl3_joint_decode_retention
                && self
                    .decode_slab
                    .as_ref()
                    .is_some_and(|s| s.slots.contains(id))
        })?;
        let mut bank_view = stage
            .try_slice_mut(..bank)
            .ok_or("missing early expert bank")?;
        let mut staged = HashMap::with_capacity(writes.len());
        for (id, start, size) in writes {
            let (planes, end) = self.stage_expert_view(dev, stream, id, &mut bank_view, start)?;
            if end != start + size {
                return Err("quartet payload differs from its reservation".into());
            }
            staged.insert(id, (start, size, planes));
            dev.first_four_upload_bytes
                .set(dev.first_four_upload_bytes.get() + size as u64);
        }
        Ok(QuartetBank {
            bytes: bank,
            staged,
        })
    }
    fn stage_expert_view(
        &mut self,
        dev: &Dev,
        stream: &Arc<CudaStream>,
        id: u32,
        stage: &mut CudaViewMut<'_, u8>,
        start: usize,
    ) -> Result<([u64; 12], usize), String> {
        let prof_t0 = if dev.prof_enabled {
            let _ = stream.synchronize();
            Some(std::time::Instant::now())
        } else {
            None
        };
        let host = self
            .host
            .get(id as usize)
            .ok_or("routed expert id is out of range")?;
        let base = stage.device_ptr_mut(stream).0;
        let mut descriptors = [0; 12];
        let end = start
            .checked_add(bytes(host))
            .ok_or("shared EXL3 offset overflow")?;
        // The slab is sized for payload bytes, excluding interspersed codebook markers.
        if start.is_multiple_of(4)
            && let Some(upload) = LinearUpload::select(
                host,
                dev.exl3_options.contiguous_uploads,
                dev.exl3_segmented_for_request,
                Some(end - start),
            )
        {
            upload.copy(stream, stage, start, true)?;
            descriptors = upload.descriptors(host, base + start as u64);
            self.upload_calls += upload.ranges.len() as u64;
        } else {
            let mut offset = start;
            for (part, plane) in planes(host).iter().enumerate() {
                for (field, data) in [plane.trellis, plane.input_scales, plane.output_scales]
                    .into_iter()
                    .enumerate()
                {
                    let mut view = stage
                        .try_slice_mut(offset..offset + data.len())
                        .ok_or("shared EXL3 upload exceeds its reserved storage")?;
                    #[cfg(feature = "inkling-host-experts")]
                    let cached = wave_gather::cached_span(data);
                    #[cfg(feature = "inkling-host-experts")]
                    let (data, pageable) = (cached.unwrap_or(data), cached.is_none());
                    stream
                        .memcpy_htod(data, &mut view)
                        .map_err(|e| format!("staging routed EXL3 expert {id}: {e:?}"))?;
                    #[cfg(feature = "inkling-host-experts")]
                    if pageable {
                        wave_gather::release_span(data);
                    }
                    descriptors[part * 4 + field] = base + offset as u64;
                    offset += data.len();
                }
                descriptors[part * 4 + 3] = plane.bits as u64;
            }
            self.upload_calls += 9;
        }
        self.misses += 1;
        self.copied += (end - start) as u64;
        if let Some(t0) = prof_t0 {
            let _ = stream.synchronize();
            dev.prof_h2d_ns
                .set(dev.prof_h2d_ns.get() + t0.elapsed().as_nanos() as u64);
        }
        Ok((descriptors, end))
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_banked_wave(
        &mut self,
        dev: &Dev,
        stream: &Arc<CudaStream>,
        wave: &expert_waves::ExpertWave,
        routed: &[u32],
        grouped_tile: Option<usize>,
        bank: &mut CudaViewMut<'_, u8>,
        descriptors: &mut HashMap<u32, [u64; 12]>,
    ) -> Result<Option<wave_packet::Packet>, String> {
        let uploads = &wave.uploads;
        #[cfg(not(feature = "inkling-host-experts"))]
        let _ = (routed, grouped_tile);
        #[cfg(feature = "inkling-host-experts")]
        if matches!(
            dev.wave_transfer_mode,
            wave_transfer::Mode::OverlapGather
                | wave_transfer::Mode::GatherDeferredRetained
                | wave_transfer::Mode::GatherPinnedRetained
                | wave_transfer::Mode::GatherResidentFirst
                | wave_transfer::Mode::GatherGroupedRetained
                | wave_transfer::Mode::GatherGroupedResidentFirst
                | wave_transfer::Mode::GatherFile
                | wave_transfer::Mode::GatherSpread
                | wave_transfer::Mode::GatherBlock256
                | wave_transfer::Mode::GatherPacket
                | wave_transfer::Mode::GatherRegistered
                | wave_transfer::Mode::GatherRegisteredBatch
        ) {
            let base = bank.device_ptr_mut(stream).0;
            let capacity = bank.len().min(wave_gather::MAX_SLOT_BYTES);
            let mut spans = Vec::with_capacity(uploads.len() * 2);
            let mut files = Vec::new();
            let mut payload = 0;
            for &(id, start) in uploads {
                let host = self
                    .host
                    .get(id as usize)
                    .ok_or("invalid gather expert id")?;
                let size = bytes(host);
                // Only copy a contiguous payload with independently verified plane offsets.
                // Gapped waves or other host layouts use the existing direct-upload path.
                if start != payload || size > capacity - payload {
                    break;
                }
                let Some(linear) = LinearUpload::select(host, true, true, Some(size))
                    .filter(|linear| linear.bytes() == size)
                else {
                    break;
                };
                if dev.wave_transfer_mode == wave_transfer::Mode::GatherFile
                    && let Some(span) = &host.upload_span
                    && let [source] = linear.ranges
                    && std::ptr::eq(*source, span.bytes)
                    && let Some((file, offset)) = span.backing
                {
                    files.push(wave_gather::FileSpan {
                        index: spans.len(),
                        file,
                        offset,
                    });
                }
                spans.extend_from_slice(linear.ranges);
                descriptors.insert(id, linear.descriptors(host, base + start as u64));
                payload += size;
            }
            if payload > 0 && descriptors.len() == uploads.len() {
                let streams = dev
                    .wave_transfer_streams
                    .as_ref()
                    .ok_or("missing gather stream")?;
                let mut gather = streams.gather.borrow_mut();
                if gather.is_none() {
                    *gather = Some(wave_gather::Gather::new(stream)?);
                }
                let packet = if dev.wave_transfer_mode == wave_transfer::Mode::GatherPacket
                    && let Some(layout) =
                        wave_packet::Layout::new(base, payload, wave.pairs.len(), capacity)
                {
                    wave_packet::Packet::prepare(layout, wave, routed, descriptors, grouped_tile)?
                } else {
                    None
                };
                let dma_bytes = if let Some(p) = &packet {
                    spans.extend(p.tail(&wave.pairs));
                    p.layout.end
                } else {
                    payload
                };
                let registration = if dev.wave_transfer_mode.registered() {
                    Some((
                        dev.registered_pages
                            .as_ref()
                            .ok_or("missing registered expert pages")?,
                        dev.wave_transfer_mode == wave_transfer::Mode::GatherRegisteredBatch,
                    ))
                } else {
                    None
                };
                let stats = gather.as_mut().unwrap().submit(
                    &spans,
                    dma_bytes,
                    bank,
                    dev.wave_transfer_mode == wave_transfer::Mode::GatherBlock256,
                    &files,
                    registration,
                )?;
                if registration.is_some() {
                    dev.registered_direct_bytes
                        .set(dev.registered_direct_bytes.get() + stats.direct_bytes);
                    dev.registered_copy_ranges
                        .set(dev.registered_copy_ranges.get() + stats.ranges);
                    dev.registered_copy_submissions
                        .set(dev.registered_copy_submissions.get() + stats.submissions);
                }
                if !files.is_empty() {
                    let read = files
                        .iter()
                        .map(|f| spans[f.index].len() as u64)
                        .sum::<u64>();
                    dev.gathered_file_bytes
                        .set(dev.gathered_file_bytes.get() + read);
                    dev.gathered_file_reads
                        .set(dev.gathered_file_reads.get() + files.len() as u64);
                }
                if packet.is_some() {
                    dev.gathered_metadata_waves
                        .set(dev.gathered_metadata_waves.get() + 1);
                    dev.gathered_metadata_bytes
                        .set(dev.gathered_metadata_bytes.get() + (dma_bytes - payload) as u64);
                }
                self.upload_calls += stats.submissions;
                self.copied += payload as u64;
                self.misses += uploads.len() as u64;
                dev.gathered_upload_waves
                    .set(dev.gathered_upload_waves.get() + 1);
                dev.gathered_upload_bytes
                    .set(dev.gathered_upload_bytes.get() + payload as u64);
                dev.gathered_wait_ns
                    .set(dev.gathered_wait_ns.get() + stats.wait_ns);
                dev.gathered_prepare_ns
                    .set(dev.gathered_prepare_ns.get() + stats.prepare_ns);
                return Ok(packet);
            }
            descriptors.clear();
        }
        if dev.wave_transfer_mode.batches() {
            let base = bank.device_ptr_mut(stream).0;
            let mut batch = wave_copy::Batch::new(base, bank.len(), 2 * uploads.len());
            let mut payload = 0;
            for &(id, start) in uploads {
                let host = self
                    .host
                    .get(id as usize)
                    .ok_or("invalid batch expert id")?;
                let size = bytes(host);
                let Some(linear) = LinearUpload::select(
                    host,
                    dev.exl3_options.contiguous_uploads,
                    dev.exl3_segmented_for_request,
                    Some(size),
                )
                .filter(|_| start.is_multiple_of(4)) else {
                    break;
                };
                let mut end = start;
                for &source in linear.ranges {
                    end = batch.push(source, end)?;
                }
                if end - start != size {
                    return Err("expert batch source differs from planned payload".into());
                }
                payload += size as u64;
                descriptors.insert(id, linear.descriptors(host, base + start as u64));
            }
            if descriptors.len() == uploads.len() {
                let ranges = batch.len();
                // The cache borrows immutable checkpoint mappings for the route lifetime.
                // Its bank is owned by the route and fenced before the next compute or reuse.
                unsafe { batch.submit(stream)? };
                self.upload_calls += 1;
                self.copied += payload;
                self.misses += uploads.len() as u64;
                dev.batched_upload_waves
                    .set(dev.batched_upload_waves.get() + 1);
                dev.batched_upload_ranges
                    .set(dev.batched_upload_ranges.get() + ranges as u64);
                return Ok(None);
            }
            // A checkpoint with other layouts keeps the ordinary field-by-field transfers.
            descriptors.clear();
        }
        for &(id, offset) in uploads {
            descriptors.insert(id, self.stage_expert_view(dev, stream, id, bank, offset)?.0);
        }
        Ok(None)
    }

    pub(super) fn decode_slot_bytes(&self) -> usize {
        self.decode_slab
            .as_ref()
            .and_then(|s| s.buffer.as_ref())
            .map_or(0, CudaSlice::len)
    }
    pub(super) fn decode_seed_ids(&self) -> &[u32] {
        &self.decode_seed_ids
    }
    pub(super) fn base_decode_slots(&self) -> usize {
        self.decode_slot_geometry.0
    }
    pub(super) fn resize_decode_slots(&mut self, target: usize, tier: usize, offset: usize) {
        let (base, stride) = self.decode_slot_geometry;
        if target == 0 && base == 0 {
            self.decode_slab = None;
            return;
        }
        let cache = self.decode_slab.get_or_insert_with(|| DecodeSlab {
            visits: None,
            slots: decode_slots::Slots::new(0),
            pointers: Vec::new(),
            buffer: None,
            base_slots: base,
            extra: Vec::new(),
            stride,
        });
        let previous = cache.pointers.len();
        cache.extra.truncate(target - base);
        cache
            .extra
            .extend((previous..target).map(|i| (tier, offset + (i - previous) * stride)));
        cache.pointers.resize(target, [0; 12]);
        cache.slots.resize(target);
    }
    pub(super) fn clear_decode_slots(&mut self) {
        if let Some(slab) = &mut self.decode_slab {
            slab.slots.clear();
            slab.visits = None;
        }
    }
    fn decode_descriptors(
        &mut self,
        dev: &Dev,
        ids: &[u32],
        stage: &mut CudaSlice<u8>,
        tiers: &mut [KvPlane],
    ) -> Result<Vec<u64>, String> {
        let Some(mut slab) = self.decode_slab.take() else {
            return self.staged_descriptors(dev, ids, stage);
        };
        let result = (|| {
            let mut next_offset = 0;
            let mut descriptors = Vec::with_capacity(ids.len() * 12);
            for &id in ids {
                if let Some(resident) = self.entries.get(&id) {
                    descriptors.extend(resident.storage.descriptors(dev).into_iter().flatten());
                    self.hits += 1;
                    continue;
                }
                match slab.slots.lookup(id, ids) {
                    decode_slots::Lookup::Hit(slot) => {
                        descriptors.extend(slab.pointers[slot]);
                        self.hits += 1;
                    }
                    decode_slots::Lookup::Fill(slot) => {
                        let (mut buffer, start) = slab.target(slot, tiers);
                        let (pointers, _) =
                            self.stage_expert_view(dev, &dev.st, id, &mut buffer, start)?;
                        slab.pointers[slot] = pointers;
                        slab.slots.publish(slot, id);
                        descriptors.extend(pointers);
                    }
                    decode_slots::Lookup::Bypass => {
                        let (pointers, end) = self.stage_expert(dev, id, stage, next_offset)?;
                        next_offset = end;
                        descriptors.extend(pointers);
                    }
                }
            }
            Ok(descriptors)
        })();
        self.decode_slab = Some(slab);
        result
    }

    /// Fill per-layer slots only for the GPU ranks that will actually run. A
    /// retained descriptor is valid through every wave in the current layer.
    #[allow(clippy::too_many_arguments)]
    fn retain_decode_experts(
        &mut self,
        dev: &Dev,
        ids: &[u32],
        positions: Option<&[u32]>,
        top: usize,
        sizes: &mut [usize],
        tiers: &mut [KvPlane],
        retained: &mut HashMap<u32, [u64; 12]>,
        early: Option<(&QuartetBank, &CudaSlice<u8>)>,
        mut deferred: Option<&mut DeferredRetained>,
    ) -> Result<usize, String> {
        let ordered = if let Some(policy) = &dev.exl3_prompt_retention {
            let cache = self.decode_slab.as_ref().ok_or("missing decode slots")?;
            Some(
                cache
                    .slots
                    .prompt_order(ids, positions, top, sizes, policy)?,
            )
        } else {
            None
        };
        let mut cache = self.decode_slab.take().ok_or("missing decode slots")?;
        let mut owners = std::mem::replace(&mut cache.slots, decode_slots::Slots::new(0));
        let mut visits = cache.visits.take();
        let transitions = match &dev.decode_visit_sessions {
            Some((VisitScoring::Transitions, _)) => self.transition_hints.clone(),
            _ => None,
        };
        let upload = |id, slot| {
            if let Some(pending) = deferred.as_mut() {
                pending.fills.push((id, slot));
                return Ok(());
            }
            let (mut target, start) = cache.target(slot, tiers);
            cache.pointers[slot] = if let Some((bank, stage)) = early
                && let Some(&(offset, size, planes)) = bank.staged.get(&id)
            {
                let source = stage
                    .try_slice(offset..offset + size)
                    .ok_or("missing quartet source")?;
                let mut destination = target
                    .try_slice_mut(start..start + size)
                    .ok_or("missing retained destination")?;
                let relocated = quartet_stage::relocate(
                    planes,
                    source.device_ptr(&dev.st).0,
                    destination.device_ptr_mut(&dev.st).0,
                    size,
                )?;
                dev.st
                    .memcpy_dtod(&source, &mut destination)
                    .map_err(|e| format!("promote quartet expert {id}: {e:?}"))?;
                dev.first_four_promoted_bytes
                    .set(dev.first_four_promoted_bytes.get() + size as u64);
                relocated
            } else {
                self.stage_expert_view(dev, &dev.st, id, &mut target, start)?
                    .0
            };
            Ok(())
        };
        let result = if let Some((scoring, sessions)) = dev.decode_visit_sessions.as_ref() {
            let history = visits.get_or_insert_with(Default::default);
            history.set_scoring(*scoring);
            if let Some(table) = transitions.as_deref() {
                history.retain_with_hints(
                    &mut owners,
                    sessions,
                    ids,
                    top,
                    sizes,
                    Some(table),
                    upload,
                )
            } else {
                history.retain(&mut owners, sessions, ids, top, sizes, upload)
            }
        } else {
            visits = None;
            owners.retain_routed(ordered.as_deref().unwrap_or(ids), sizes, upload)
        };
        if result.is_ok()
            && visits
                .as_ref()
                .is_some_and(super::decode_visits::VisitRetention::ranked)
        {
            dev.ranked_visit_layers
                .set(dev.ranked_visit_layers.get() + 1);
            if transitions.is_some() {
                dev.transition_hint_layers
                    .set(dev.transition_hint_layers.get() + 1);
            }
        }
        if let Ok((placed, _)) = &result {
            for &(id, slot) in placed {
                sizes[id as usize] = 0;
                if !deferred
                    .as_ref()
                    .is_some_and(|p| p.fills.contains(&(id, slot)))
                {
                    retained.insert(id, cache.pointers[slot]);
                }
            }
        }
        if let Some(pending) = deferred.filter(|p| !p.fills.is_empty()) {
            // Keep speculative owners outside the live slab. If planning, staging or
            // descriptor construction fails, the next request sees valid, empty slots.
            cache.slots = decode_slots::Slots::new(cache.pointers.len());
            if result.is_ok() {
                pending.ownership = Some((owners, visits));
            }
        } else {
            cache.visits = visits;
            cache.slots = owners;
        }
        self.decode_slab = Some(cache);
        result.map(|(_, fills)| fills)
    }

    fn upload_deferred_retained(
        &mut self,
        dev: &Dev,
        stream: &Arc<CudaStream>,
        tiers: &mut [KvPlane],
        pending: &mut DeferredRetained,
        retained: &mut HashMap<u32, [u64; 12]>,
        pageable: bool,
    ) -> Result<(), String> {
        let mut cache = self
            .decode_slab
            .take()
            .ok_or("missing deferred decode slab")?;
        let result = (|| {
            let mut fills = pending.fills.as_slice();
            while let Some(&(id, slot)) = fills.first() {
                #[cfg(feature = "inkling-host-experts")]
                if dev.wave_transfer_mode.group_retained(pageable)
                    && let Some(streams) = &dev.wave_transfer_streams
                    && Arc::ptr_eq(stream, &streams.upload)
                {
                    let count = self
                        .upload_retained_group(dev, streams, &mut cache, tiers, fills, retained)?;
                    if count > 0 {
                        fills = &fills[count..];
                        continue;
                    }
                }
                let (mut target, start) = cache.target(slot, tiers);
                let words = if pageable {
                    self.stage_expert_view(dev, stream, id, &mut target, start)?
                        .0
                } else {
                    self.stage_retained_fill(dev, stream, id, &mut target, start)?
                };
                cache.pointers[slot] = words;
                retained.insert(id, words);
                fills = &fills[1..];
            }
            (cache.slots, cache.visits) = pending
                .ownership
                .take()
                .ok_or("missing deferred decode owners")?;
            pending.fills.clear();
            Ok(())
        })();
        self.decode_slab = Some(cache);
        result
    }

    #[cfg(feature = "inkling-host-experts")]
    fn record_retained_pack(&mut self, dev: &Dev, fills: u64, bytes: u64, wait: u64, prepare: u64) {
        self.upload_calls += fills;
        self.misses += fills;
        self.copied += bytes;
        dev.pinned_retained_packs
            .set(dev.pinned_retained_packs.get() + 1);
        dev.pinned_retained_bytes
            .set(dev.pinned_retained_bytes.get() + bytes);
        dev.pinned_retained_fills
            .set(dev.pinned_retained_fills.get() + fills);
        dev.pinned_retained_prepare_ns
            .set(dev.pinned_retained_prepare_ns.get() + prepare);
        dev.pinned_retained_wait_ns
            .set(dev.pinned_retained_wait_ns.get() + wait);
    }

    #[cfg(feature = "inkling-host-experts")]
    fn upload_retained_group(
        &mut self,
        dev: &Dev,
        streams: &wave_transfer::Streams,
        cache: &mut DecodeSlab,
        tiers: &mut [KvPlane],
        fills: &[(u32, usize)],
        retained: &mut HashMap<u32, [u64; 12]>,
    ) -> Result<usize, String> {
        let mut spans = Vec::new();
        let mut group = Vec::new();
        let mut total = 0;
        for &(id, slot) in fills {
            let host = self
                .host
                .get(id as usize)
                .ok_or("invalid retained expert id")?;
            let size = bytes(host);
            let (target, start) = cache.target(slot, tiers);
            if size == 0 || size > wave_gather::MAX_SLOT_BYTES - total || !start.is_multiple_of(4) {
                break;
            }
            if start.checked_add(size).is_none_or(|end| end > target.len()) {
                return Err("invalid retained slot span".into());
            }
            let Some(linear) =
                LinearUpload::select(host, true, true, Some(size)).filter(|u| u.bytes() == size)
            else {
                break;
            };
            spans.extend_from_slice(linear.ranges);
            group.push((id, slot, total..total + size, linear));
            total += size;
        }
        if group.is_empty() {
            return Ok(0);
        }
        let count = group.len();
        if wave_gather::host_ram_cache_enabled() {
            let stream = &streams.upload;
            for (id, slot, range, linear) in group {
                let (mut storage, start) = cache.target(slot, tiers);
                let mut dest = storage
                    .try_slice_mut(start..start + range.len())
                    .ok_or("invalid retained slot span")?;
                let words =
                    linear.descriptors(&self.host[id as usize], dest.device_ptr_mut(stream).0);
                if let Some(contig) = wave_gather::cached_contiguous(linear.ranges) {
                    stream
                        .memcpy_htod(contig, &mut dest)
                        .map_err(|e| format!("upload retained direct expert: {e:?}"))?;
                } else {
                    let mut pos = 0usize;
                    for &span in linear.ranges {
                        let end = pos + span.len();
                        let cached = wave_gather::cached_span(span);
                        let src = cached.unwrap_or(span);
                        let mut sub = dest
                            .try_slice_mut(pos..end)
                            .ok_or("invalid retained sub-span")?;
                        stream
                            .memcpy_htod(src, &mut sub)
                            .map_err(|e| format!("upload retained direct span: {e:?}"))?;
                        if cached.is_none() {
                            wave_gather::release_span(src);
                        }
                        pos = end;
                    }
                }
                cache.pointers[slot] = words;
                retained.insert(id, words);
            }
            self.record_retained_pack(dev, count as u64, total as u64, 0, 0);
            return Ok(count);
        }
        let mut state = streams.gather.borrow_mut();
        if state.is_none() {
            *state = Some(wave_gather::Gather::new(&streams.upload)?);
        }
        // The destinations can be distinct borrowed KV tiers. Keep normal stream
        // tracking for each view and publish cache ownership after the complete layer.
        let (wait, prepare) =
            state
                .as_mut()
                .unwrap()
                .submit_retained(&spans, total, |packed, stream| {
                    for (id, slot, range, linear) in group {
                        let (mut storage, start) = cache.target(slot, tiers);
                        let mut dest = storage
                            .try_slice_mut(start..start + range.len())
                            .ok_or("invalid retained slot span")?;
                        let words = linear
                            .descriptors(&self.host[id as usize], dest.device_ptr_mut(stream).0);
                        stream
                            .memcpy_htod(&packed[range], &mut dest)
                            .map_err(|e| format!("upload retained group member: {e:?}"))?;
                        cache.pointers[slot] = words;
                        retained.insert(id, words);
                    }
                    Ok(())
                })?;
        self.record_retained_pack(dev, count as u64, total as u64, wait, prepare);
        Ok(count)
    }

    fn stage_retained_fill(
        &mut self,
        dev: &Dev,
        stream: &Arc<CudaStream>,
        id: u32,
        target: &mut CudaViewMut<'_, u8>,
        start: usize,
    ) -> Result<[u64; 12], String> {
        #[cfg(feature = "inkling-host-experts")]
        if matches!(
            dev.wave_transfer_mode,
            wave_transfer::Mode::GatherPinnedRetained | wave_transfer::Mode::GatherResidentFirst
        ) && let Some(streams) = &dev.wave_transfer_streams
            && Arc::ptr_eq(stream, &streams.upload)
        {
            let host = self
                .host
                .get(id as usize)
                .ok_or("invalid retained expert id")?;
            let size = bytes(host);
            if start.is_multiple_of(4)
                && size <= wave_gather::MAX_SLOT_BYTES
                && let Some(linear) = LinearUpload::select(host, true, true, Some(size))
                && linear.bytes() == size
            {
                let end = start
                    .checked_add(size)
                    .ok_or("retained upload offset overflow")?;
                let mut destination = target
                    .try_slice_mut(start..end)
                    .ok_or("invalid retained slot span")?;
                let base = destination.device_ptr_mut(stream).0;
                let words = linear.descriptors(host, base);
                let mut state = streams.gather.borrow_mut();
                if state.is_none() {
                    *state = Some(wave_gather::Gather::new(stream)?);
                }
                // The slot owns its pinned buffer until its recorded upload event retires.
                // The existing deferred-wave fence then makes the destination visible to compute.
                let stats = state.as_mut().unwrap().submit(
                    linear.ranges,
                    size,
                    &mut destination,
                    false,
                    &[],
                    None,
                )?;
                self.record_retained_pack(dev, 1, size as u64, stats.wait_ns, stats.prepare_ns);
                return Ok(words);
            }
        }
        self.stage_expert_view(dev, stream, id, target, start)
            .map(|(words, _)| words)
    }

    fn staged_descriptors(
        &mut self,
        dev: &Dev,
        ids: &[u32],
        stage: &mut CudaSlice<u8>,
    ) -> Result<Vec<u64>, String> {
        let mut offset = 0;
        let mut descriptors = Vec::with_capacity(ids.len() * 12);
        for &id in ids {
            if let Some(resident) = self.entries.get(&id) {
                descriptors.extend(resident.storage.descriptors(dev).into_iter().flatten());
                self.hits += 1;
            } else {
                let (pointers, end) = self.stage_expert(dev, id, stage, offset)?;
                descriptors.extend(pointers);
                offset = end;
            }
        }
        Ok(descriptors)
    }

    fn staged_group_descriptors(
        &mut self,
        dev: &Dev,
        ids: &[u32],
        stage: &mut CudaSlice<u8>,
        group: &staged_prefill::StagedGroup,
        slot_bytes: usize,
        slots: &mut [[u64; 12]],
    ) -> Result<Vec<u64>, String> {
        for &(id, slot) in &group.uploads {
            slots[slot] = self.stage_expert(dev, id, stage, slot * slot_bytes)?.0;
        }
        let mut descriptors = Vec::with_capacity(ids.len() * 12);
        for (&id, &slot) in ids.iter().zip(&group.pair_slots) {
            if let Some(slot) = slot {
                descriptors.extend(slots[slot]);
            } else {
                let resident = self
                    .entries
                    .get(&id)
                    .ok_or("permanent prefill expert missing")?;
                descriptors.extend(resident.storage.descriptors(dev).into_iter().flatten());
            }
        }
        self.hits += (ids.len() - group.uploads.len()) as u64;
        Ok(descriptors)
    }

    pub(super) fn set_host_priority(&mut self, scores: Vec<u32>) {
        self.host_priority = scores;
        self.planner_costs = None;
    }

    fn choose_host_chunk(
        &mut self,
        dev: &Dev,
        split: &mut host_experts::HostSplit,
        ids: &[u32],
        top: usize,
        wave_rows: usize,
        expert_wave_pairs: Option<usize>,
    ) -> Option<(host_chunk_plan::Choice, u64)> {
        let start = std::time::Instant::now();
        let segmented = dev.exl3_segmented_for_request;
        if self.planner_costs.as_ref().is_none_or(|p| p.0 != segmented) {
            let costs = self
                .host
                .iter()
                .enumerate()
                .map(|(id, expert)| {
                    let host_bytes = bytes(expert);
                    let upload_bytes =
                        LinearUpload::select(expert, self.coalesced, segmented, None)
                            .map_or(host_bytes, |upload| upload.bytes());
                    let priority = planes(expert)
                        .iter()
                        .all(|p| (1..=4).contains(&p.bits))
                        .then(|| {
                            self.host_priority
                                .get(id)
                                .map_or(host_bytes, |&p| p as usize)
                        });
                    host_chunk_plan::ExpertCost {
                        host_bytes,
                        upload_bytes,
                        priority,
                    }
                })
                .collect();
            self.planner_costs = Some((segmented, costs));
        }
        let mut resident: Vec<_> = self
            .entries
            .iter()
            .map(|(&id, r)| (r.used, id, r.bytes))
            .collect();
        resident.sort_unstable_by_key(|r| r.0);
        let entries: Vec<_> = resident
            .into_iter()
            .map(|(_, id, size)| (id, size))
            .collect();
        let state = host_chunk_plan::CacheState {
            capacity: self.capacity,
            wave_rows,
            expert_wave_pairs,
            entries: &entries,
        };
        let choice = split.choose_chunk(
            ids,
            top,
            dev.exl3_options.host_expert_ranks,
            dev.exl3_options.host_batch_width,
            &self.planner_costs.as_ref()?.1,
            &state,
        )?;
        Some((choice, start.elapsed().as_nanos() as u64))
    }

    fn cached_upload_cost(&self, dev: &Dev, id: usize) -> (bool, usize) {
        if let Some(entry) = self.entries.get(&(id as u32)) {
            return (true, entry.bytes);
        }
        let host = &self.host[id];
        let upload =
            LinearUpload::select(host, self.coalesced, dev.exl3_segmented_for_request, None);
        (
            false,
            upload
                .as_ref()
                .map_or_else(|| bytes(host), LinearUpload::bytes),
        )
    }

    fn descriptors(&mut self, dev: &Dev, ids: &[u32]) -> Result<Vec<u64>, String> {
        let active: HashSet<_> = ids.iter().copied().collect();
        let mut out = Vec::with_capacity(ids.len() * 12);
        for &id in ids {
            self.clock += 1;
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.used = self.clock;
                self.hits += 1;
            } else {
                let host = self
                    .host
                    .get(id as usize)
                    .ok_or("routed expert id is out of range")?;
                let linear = LinearUpload::select(
                    host,
                    self.coalesced,
                    dev.exl3_segmented_for_request,
                    None,
                );
                let size = linear
                    .as_ref()
                    .map_or_else(|| bytes(host), LinearUpload::bytes);
                let mut replacement = None;
                while self.used + size > self.capacity {
                    let evict = self
                        .entries
                        .iter()
                        .filter(|(k, _)| !active.contains(k))
                        .min_by_key(|(_, e)| e.used)
                        .map(|(k, _)| *k)
                        .ok_or("EXL3 selection exceeds the layer cache")?;
                    let entry = self.entries.remove(&evict).unwrap();
                    self.used -= entry.bytes;
                    if self.recycle_evictions
                        && replacement.is_none()
                        && entry.storage.can_reload(host, linear.as_ref())
                    {
                        replacement = Some(entry.storage);
                    }
                }
                let buffers = if linear.is_some() { 1 } else { 9 };
                let copies = linear.as_ref().map_or(9, |u| u.ranges.len());
                let storage = if let Some(mut replacement) = replacement {
                    replacement.reload(dev, host, linear.as_ref())?;
                    self.miss_reuses += buffers;
                    replacement
                } else if let Some(upload) = linear {
                    let buffer = upload.load(dev)?;
                    self.miss_allocations += buffers;
                    ExpertStorage::Contiguous {
                        buffer,
                        offsets: upload.offsets,
                        bits: planes(host).map(|p| p.bits),
                    }
                } else {
                    let device = [
                        DeviceProjection::load(dev, &host.gate)?,
                        DeviceProjection::load(dev, &host.up)?,
                        DeviceProjection::load(dev, &host.down)?,
                    ];
                    self.miss_allocations += buffers;
                    ExpertStorage::Separate(device)
                };
                self.upload_calls += copies as u64;
                let entry = Resident {
                    storage,
                    used: self.clock,
                    bytes: size,
                };
                self.used += size;
                self.copied += size as u64;
                self.misses += 1;
                self.entries.insert(id, entry);
            }
            for plane in self.entries[&id].storage.descriptors(dev) {
                out.extend(plane);
            }
        }
        Ok(out)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &mut self,
        dev: &Dev,
        w: &mut Work,
        ids: Option<&[u32]>,
        rows: usize,
        top: usize,
        h: usize,
        f: usize,
        caps: (f32, f32),
        before: bool,
        quartet: Option<&QuartetBank>,
    ) -> Result<(), String> {
        if rows <= 8 && self.zc_table.is_some() && self.table.is_none() && quartet.is_none() {
            self.table = self.zc_table.take();
            self.zc_active = true;
            let result = self.forward(dev, w, None, rows, top, h, f, caps, before, None);
            self.zc_active = false;
            self.zc_table = self.table.take();
            return result;
        }
        #[cfg(feature = "inkling-host-experts")]
        wave_gather::set_ram_cache_insert(rows <= 8);
        let scratch = w.exl.as_ref().ok_or("missing EXL3 routing workspace")?;
        let rows_per_tile = scratch.pair_capacity.min(65535) / top;
        let max_rows = if self.table.is_some() {
            rows_per_tile
        } else if self.fixed_ids.is_some() {
            1
        } else {
            (self.capacity / self.max_expert / top).min(rows_per_tile)
        };
        if max_rows == 0 {
            return Err("EXL3 layer cache must hold one full routed token".into());
        }
        let mut host_split = if dev.exl3_options.host_expert_ranks > 0
            && dev.host_prefill_max_uses != Some(0)
            && self.table.is_none()
        {
            // A single routed row sees the cache that will serve it. Earlier rows
            // in a prompt wave can change the entries before later rows execute.
            let use_cache = rows == 1
                && self.fixed_ids.is_none()
                && (dev.exl3_options.host_cold_only || dev.exl3_gpu_miss_floor_for_call > 0);
            let joint_retained = dev.exl3_joint_decode_retention
                && (dev.exl3_options.host_gpu_expert_waves || dev.exl3_expert_major_for_request);
            let retained_routing = dev.exl3_options.host_retained_routing
                && self.fixed_ids.is_some()
                && ((rows == 1 && dev.exl3_decode_slots_for_request) || joint_retained);
            host_experts::HostSplit::plan(
                dev,
                w,
                self.host,
                |id| {
                    self.fixed_ids
                        .as_ref()
                        .is_some_and(|fixed| fixed.contains(&id))
                        || (use_cache && self.entries.contains_key(&id))
                        || (retained_routing
                            && self
                                .decode_slab
                                .as_ref()
                                .is_some_and(|slab| slab.slots.contains(id)))
                },
                retained_routing && joint_retained && rows == 2,
                &self.host_priority,
                self.prefill_slab.as_ref().map(|s| s.host_sizes.as_slice()),
                ids.ok_or("missing host split routing IDs")?,
                rows,
                top,
                h,
                before,
            )?
        } else {
            None
        };
        let copied_before = self.copied;
        let grouped_gpu_limit = (rows > 1
            && rows * top <= 65535
            && (dev.exl3_expert_major_for_request || dev.exl3_options.host_gpu_expert_waves))
            .then_some(scratch.pair_capacity.min(65535));
        let plan = if rows > 1
            && dev.host_prefill_max_uses.is_none()
            && dev.exl3_options.host_cache_plan
            && dev.exl3_options.host_batch_width > 0
            && self.fixed_ids.is_none()
            && let (Some(split), Some(routed)) = (host_split.as_mut(), ids)
        {
            self.choose_host_chunk(
                dev,
                split,
                &routed[..rows * top],
                top,
                max_rows,
                grouped_gpu_limit,
            )
        } else {
            None
        };
        let host = self.host;
        let code = self.codebook;
        let split = host_split.as_ref();
        #[cfg(feature = "inkling-host-experts")]
        let early_prefill =
            grouped_gpu_limit.and_then(|_| split?.early_prefill_config(dev, h, top));
        #[cfg(feature = "inkling-host-experts")]
        let early = {
            let retained = (rows == 1 && dev.exl3_decode_slots_for_request)
                || (rows == 2
                    && dev.exl3_joint_decode_retention
                    && grouped_gpu_limit.is_some()
                    && dev.exl3_options.host_batch_width > 0);
            (rows == 1 && dev.exl3_options.host_decode_overlap)
                || (dev.exl3_options.host_upload_overlap
                    && retained
                    && self.fixed_ids.is_some()
                    && split.zip(ids).is_some_and(|(split, routed)| {
                        split.needs_device_upload(routed, top, |id| {
                            self.entries.contains_key(&id)
                                || self
                                    .decode_slab
                                    .as_ref()
                                    .is_some_and(|s| s.slots.contains(id))
                        })
                    }))
        };
        let mut submit = |pending| {
            let feedback = split
                .and_then(|split| split.prediction)
                .map(|p| (p, dev.host_expert_compute_ns.get()));
            let result = self.forward_routed(
                dev,
                w,
                ids,
                rows,
                top,
                h,
                f,
                caps,
                before,
                max_rows,
                grouped_gpu_limit,
                split,
                pending,
                quartet,
            );
            // A partially submitted upload must finish before the caller can drop or reuse
            // the weights and workspace. Successful waves always join onto the main stream.
            if result.is_err()
                && dev.wave_transfer_mode.overlaps()
                && let Some(streams) = &dev.wave_transfer_streams
            {
                streams
                    .upload
                    .synchronize()
                    .map_err(|e| format!("drain expert upload stream: {e:?}"))?;
            } else if result.is_err() && dev.wave_transfer_mode == wave_transfer::Mode::SerialBatch
            {
                dev.st
                    .synchronize()
                    .map_err(|e| format!("drain serial expert copy batch: {e:?}"))?;
            }
            if result.is_ok()
                && let (Some((prediction, before)), Some(profile)) =
                    (feedback, dev.host_prefill_visit_profile.as_ref())
            {
                dev.host_prefill_profiled_layers
                    .set(dev.host_prefill_profiled_layers.get() + 1);
                if profile.observe(
                    prediction,
                    dev.host_expert_compute_ns.get().saturating_sub(before),
                ) {
                    dev.host_prefill_feedback_updates
                        .set(dev.host_prefill_feedback_updates.get() + 1);
                }
            }
            result
        };
        #[cfg(feature = "inkling-host-experts")]
        if (early || early_prefill.is_some())
            && let Some(split) = split
        {
            let routed = ids.ok_or("missing host split ranks")?;
            let batch_width = dev.exl3_options.host_batch_width;
            dev.host_worker.run(
                || {
                    split.compute_worker(
                        host,
                        routed,
                        h,
                        f,
                        top,
                        code,
                        caps,
                        batch_width,
                        early_prefill,
                    )
                },
                |result| submit(Some(result)),
            )??;
        } else {
            submit(None)?;
        }
        #[cfg(not(feature = "inkling-host-experts"))]
        {
            let _ = (host, code);
            submit(None)?;
        }
        if let Some((choice, elapsed_ns)) = plan {
            let mut counters = dev.host_plan.get();
            counters.calls += 1;
            counters.changed += u64::from(choice.grouped);
            counters.elapsed_ns += elapsed_ns;
            counters.baseline_gpu += choice.baseline_gpu as u64;
            counters.selected_gpu += choice.selected_gpu as u64;
            counters.observed_gpu += self.copied - copied_before;
            counters.baseline_host += choice.baseline_host as u64;
            counters.selected_host += choice.selected_host as u64;
            dev.host_plan.set(counters);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_routed(
        &mut self,
        dev: &Dev,
        w: &mut Work,
        ids: Option<&[u32]>,
        rows: usize,
        top: usize,
        h: usize,
        f: usize,
        caps: (f32, f32),
        before: bool,
        max_rows: usize,
        grouped_gpu_limit: Option<usize>,
        host_split: Option<&host_experts::HostSplit>,
        pending: Option<host_experts::HostResult>,
        early: Option<&QuartetBank>,
    ) -> Result<(), String> {
        let st = &dev.st;
        // Tensor-core products for multi-row prefill; decode keeps the exact kernels.
        let mma = rows > 8 && exl3_mma_enabled();
        expert_product_groups::set_max_group_rows(if mma { 1 << 16 } else { 4 });
        unsafe { memra_exl3_set_mma(i32::from(mma)) };
        let mut groups = Vec::new();
        let mut waves = Vec::new();
        let mut retained = HashMap::new();
        let mut retained_fills = 0;
        let mut deferred = DeferredRetained::default();
        let mut slot_bytes = 0;
        let mut bank_bytes = 0;
        let banked_transfer = !matches!(
            dev.wave_transfer_mode,
            wave_transfer::Mode::Single | wave_transfer::Mode::FirstFour
        );
        let mut slot_descriptors = Vec::new();
        let misses_before = self.misses;
        let scratch = w.exl.as_mut().ok_or("missing EXL3 routing workspace")?;
        if let Some(split) = host_split {
            if let Some(limit) = grouped_gpu_limit {
                let routed = ids
                    .and_then(|v| v.get(..rows * top))
                    .ok_or("missing routed cache pairs")?;
                let device_pairs = split.device_pairs(top)?;
                waves = if let Some(slab) = &self.prefill_slab {
                    let stage = scratch
                        .shared_upload
                        .as_ref()
                        .ok_or("missing fixed expert upload slab")?;
                    let stage_bytes = stage.len();
                    if (dev.exl3_joint_decode_retention || dev.exl3_prompt_retention.is_some())
                        && self.decode_slab.is_some()
                    {
                        let mut sizes = slab.host_sizes.clone();
                        let gpu_ids = expert_waves::selected_ids(routed, &device_pairs)?;
                        retained_fills = self.retain_decode_experts(
                            dev,
                            &gpu_ids,
                            Some(&device_pairs),
                            top,
                            &mut sizes,
                            &mut scratch.borrowed_decode,
                            &mut retained,
                            None,
                            None,
                        )?;
                        let (mut planned, bank) = expert_waves::plan_uploads(
                            &gpu_ids,
                            &sizes,
                            stage_bytes,
                            banked_transfer,
                        )?;
                        expert_waves::restore_pair_positions(&mut planned, &device_pairs);
                        bank_bytes = bank;
                        planned
                    } else if banked_transfer {
                        let (planned, bank) = expert_waves::plan_banked_selected(
                            routed,
                            &device_pairs,
                            &slab.host_sizes,
                            stage_bytes,
                        )?;
                        bank_bytes = bank;
                        planned
                    } else {
                        expert_waves::plan_staged_selected(
                            routed,
                            &device_pairs,
                            &slab.host_sizes,
                            stage_bytes,
                        )?
                    }
                } else {
                    expert_waves::plan_cached_selected(
                        routed,
                        &device_pairs,
                        self.host.len(),
                        self.capacity,
                        limit,
                        |id| self.cached_upload_cost(dev, id),
                    )?
                };
                dev.host_grouped_gpu_waves
                    .set(dev.host_grouped_gpu_waves.get() + waves.len() as u64);
            } else {
                waves = split.device_waves(top, max_rows)?;
            }
        } else if rows > 1
            && dev.exl3_expert_major_for_request
            && self.table.is_none()
            && self.fixed_ids.is_none()
            && rows * top <= 65535
        {
            let routed = ids
                .and_then(|v| v.get(..rows * top))
                .ok_or("missing routed cache pairs")?;
            waves = expert_waves::plan_cached(routed, self.host.len(), self.capacity, |id| {
                self.cached_upload_cost(dev, id)
            })?;
        } else if (rows > 1 || dev.wave_transfer_mode.resident_first())
            && dev.exl3_reuse_for_request
            && !self.zc_active
            && let Some(slab) = &self.prefill_slab
        {
            let stage = scratch
                .shared_upload
                .as_ref()
                .ok_or("missing shared EXL3 upload storage")?;
            slot_bytes = slab.slot_bytes;
            let slots = (stage.len() / slot_bytes).min(self.host.len());
            if slots >= top {
                let routed = ids
                    .and_then(|v| v.get(..rows * top))
                    .ok_or("missing routed prefill pairs")?;
                if dev.exl3_expert_major_for_request && routed.len() <= 65535 {
                    if early.is_some()
                        || (dev.exl3_joint_decode_retention || dev.exl3_prompt_retention.is_some())
                            && self.decode_slab.is_some()
                    {
                        let mut sizes = slab.host_sizes.clone();
                        if (dev.exl3_joint_decode_retention || dev.exl3_prompt_retention.is_some())
                            && self.decode_slab.is_some()
                        {
                            retained_fills = self.retain_decode_experts(
                                dev,
                                routed,
                                None,
                                top,
                                &mut sizes,
                                &mut scratch.borrowed_decode,
                                &mut retained,
                                early.map(|bank| (bank, stage)),
                                (matches!(
                                    dev.wave_transfer_mode,
                                    wave_transfer::Mode::GatherDeferredRetained
                                        | wave_transfer::Mode::GatherPinnedRetained
                                        | wave_transfer::Mode::GatherResidentFirst
                                        | wave_transfer::Mode::GatherGroupedRetained
                                        | wave_transfer::Mode::GatherGroupedResidentFirst
                                ) && dev.decode_visit_sessions.is_some()
                                    && early.is_none())
                                .then_some(&mut deferred),
                            )?;
                        }
                        let reserved =
                            early
                                .filter(|bank| !bank.staged.is_empty())
                                .map_or(0, |bank| {
                                    for (&id, &(_, _, planes)) in &bank.staged {
                                        if sizes[id as usize] != 0 {
                                            sizes[id as usize] = 0;
                                            retained.insert(id, planes);
                                            retained_fills += 1;
                                        }
                                    }
                                    bank.bytes
                                });
                        (waves, bank_bytes) = expert_waves::plan_uploads(
                            routed,
                            &sizes,
                            stage.len() - reserved,
                            banked_transfer,
                        )?;
                        if reserved > 0 {
                            for wave in &mut waves {
                                for (_, offset) in &mut wave.uploads {
                                    *offset += reserved;
                                }
                            }
                        }
                    } else {
                        (waves, bank_bytes) = expert_waves::plan_uploads(
                            routed,
                            &slab.host_sizes,
                            stage.len(),
                            banked_transfer,
                        )?;
                    }
                } else {
                    groups = staged_prefill::plan(
                        routed,
                        top,
                        &slab.host_sizes,
                        slots,
                        scratch.pair_capacity.min(65535) / top,
                    )?;
                    slot_descriptors.resize(slots, [0; 12]);
                }
            }
        }
        let mut resident_first = false;
        if !deferred.fills.is_empty() {
            let postponed = bank_bytes > 0
                && dev.wave_transfer_streams.is_some()
                && expert_waves::defer_retained_pairs(
                    &mut waves,
                    ids.ok_or("missing deferred routes")?,
                    &deferred.fills,
                );
            if bank_bytes == 0
                && dev.wave_transfer_streams.is_some()
                && dev.wave_transfer_mode.resident_first()
            {
                resident_first = expert_waves::split_retained_only(
                    &mut waves,
                    ids.ok_or("missing retained-only routes")?,
                    &deferred.fills,
                );
            }
            if !postponed && !resident_first {
                self.upload_deferred_retained(
                    dev,
                    st,
                    &mut scratch.borrowed_decode,
                    &mut deferred,
                    &mut retained,
                    false,
                )?;
            }
        }
        if rows == 1 && !resident_first && bank_bytes == 0 && deferred.fills.is_empty() {
            waves.clear();
        }
        if bank_bytes > 0 && rows > 1 && dev.wave_transfer_mode == wave_transfer::Mode::GatherSpread
        {
            expert_waves::spread_resident_tiles(
                &mut waves,
                dev.expert_wave_pair_tile.unwrap_or(scratch.pair_capacity),
            );
        }
        let arena_slots = w.projection_work.len() / h;
        let target = dev
            .compact_rank_target
            .unwrap_or(arena_slots)
            .min(arena_slots);
        let mut compact = if rows > 1
            && top <= 127
            && rows * top <= 65535
            && rows * top > target
            && !waves.is_empty()
            && host_split.is_none()
        {
            let tile = dev.expert_wave_pair_tile.unwrap_or(scratch.pair_capacity);
            let plan = rank_storage::RankStorage::plan(&waves, rows, top, tile, target)?;
            if plan.slots > w.projection_work.len() / h {
                return Err("compact expert down rows exceed projection workspace".into());
            }
            dev.compact_rank_saved_slots
                .set(dev.compact_rank_saved_slots.get() + (rows * top - plan.slots) as u64);
            Some(CompactDown::prepare(dev, &mut w.dscr, plan)?)
        } else {
            None
        };
        let streams = dev
            .wave_transfer_streams
            .as_ref()
            .filter(|_| resident_first || (bank_bytes > 0 && dev.wave_transfer_mode.overlaps()));
        if let Some(streams) = streams
            && bank_bytes > 0
        {
            streams
                .begin(st)
                .map_err(|e| format!("start expert wave transfers: {e:?}"))?;
        }
        let mut retained_inflight = false;
        if resident_first && let Some(transfer) = streams {
            let before = self.copied;
            let uploaded = self.upload_deferred_retained(
                dev,
                &transfer.upload,
                &mut scratch.borrowed_decode,
                &mut deferred,
                &mut retained,
                false,
            );
            if let Err(err) = uploaded {
                let _ = transfer.before_compute(st);
                return Err(err);
            }
            let bytes = self.copied - before;
            dev.retained_only_split_bytes
                .set(dev.retained_only_split_bytes.get() + bytes);
            dev.retained_only_split_layers
                .set(dev.retained_only_split_layers.get() + 1);
            dev.deferred_retained_bytes
                .set(dev.deferred_retained_bytes.get() + bytes);
            dev.deferred_retained_layers
                .set(dev.deferred_retained_layers.get() + 1);
            retained_inflight = true;
        }
        let mut cold_wave = 0usize;
        let mut planned = groups.iter();
        let mut wave_iter = waves.iter();
        let mut start = 0;
        while start < rows {
            let wave = wave_iter.next();
            let tile_pairs = if wave.is_some() && rows > 1 {
                dev.expert_wave_pair_tile.unwrap_or(scratch.pair_capacity)
            } else {
                scratch.pair_capacity
            };
            let banked = bank_bytes > 0 && wave.is_some_and(|w| !w.uploads.is_empty());
            let group = planned.next();
            let count = group.map_or_else(
                || max_rows.min(rows - start),
                |g| {
                    debug_assert_eq!(g.first_row, start);
                    g.row_count
                },
            );
            let pairs = wave.map_or(count * top, |w| w.pairs.len());
            // Unmapped products address only this local tile. Mapped products can address
            // every rank in the grant, including positions later filled by the host.
            let down_slots = if wave.is_some() {
                rows * top
            } else {
                count * top
            };
            if compact.is_none() && down_slots > arena_slots {
                return Err("dense expert down rows exceed projection workspace".into());
            }
            let first = start * top;
            let mut product_group_counts = Vec::new();
            let (desc_ptr, ids_ptr) = if let Some(wave) = wave {
                let routed = ids.ok_or("missing expert wave routes")?;
                let grouped_tile =
                    (rows > 1 && dev.exl3_grouped_products_for_request).then_some(tile_pairs);
                let mut packet = None;
                let mut desc = if host_split.is_some()
                    && self.fixed_ids.is_some()
                    && grouped_gpu_limit.is_none()
                {
                    let gpu_ids: Vec<_> = wave.pairs.iter().map(|&p| routed[p as usize]).collect();
                    let stage = scratch
                        .shared_upload
                        .as_mut()
                        .ok_or("missing shared host split upload storage")?;
                    if rows == 1 && dev.exl3_decode_slots_for_request {
                        self.decode_descriptors(dev, &gpu_ids, stage, &mut scratch.borrowed_decode)?
                    } else {
                        self.staged_descriptors(dev, &gpu_ids, stage)?
                    }
                } else if self.fixed_ids.is_none() {
                    let ids = wave
                        .pairs
                        .iter()
                        .map(|&p| routed[p as usize])
                        .collect::<Vec<_>>();
                    self.descriptors(dev, &ids)?
                } else {
                    let stage = scratch
                        .shared_upload
                        .as_mut()
                        .ok_or("missing expert wave slab")?;
                    let mut desc_by_id = HashMap::with_capacity(wave.uploads.len());
                    if retained_inflight && wave_iter.len() == 0 {
                        let transfer = streams.ok_or("missing retained-only upload stream")?;
                        transfer
                            .before_compute(st)
                            .map_err(|e| format!("join retained-only uploads: {e:?}"))?;
                        retained_inflight = false;
                    }
                    if banked {
                        let stream = streams.map_or(st, |s| &s.upload);
                        if let Some(s) = streams {
                            s.before_copy(cold_wave)
                                .map_err(|e| format!("wait for expert bank: {e:?}"))?;
                        }
                        if !deferred.fills.is_empty() {
                            let before = self.copied;
                            self.upload_deferred_retained(
                                dev,
                                stream,
                                &mut scratch.borrowed_decode,
                                &mut deferred,
                                &mut retained,
                                false,
                            )?;
                            dev.deferred_retained_bytes
                                .set(dev.deferred_retained_bytes.get() + (self.copied - before));
                            dev.deferred_retained_layers
                                .set(dev.deferred_retained_layers.get() + 1);
                        }
                        let start = (cold_wave % 2) * bank_bytes;
                        let mut bank = stage
                            .try_slice_mut(start..start + bank_bytes)
                            .ok_or("invalid expert upload bank")?;
                        packet = self.stage_banked_wave(
                            dev,
                            stream,
                            wave,
                            routed,
                            grouped_tile,
                            &mut bank,
                            &mut desc_by_id,
                        )?;
                        dev.banked_upload_waves
                            .set(dev.banked_upload_waves.get() + 1);
                    } else {
                        for &(id, offset) in &wave.uploads {
                            desc_by_id.insert(id, self.stage_expert(dev, id, stage, offset)?.0);
                        }
                    }
                    let desc = if packet.is_some() {
                        Vec::new()
                    } else {
                        wave.descriptors(routed, |id, words| {
                            if let Some(staged) = desc_by_id.get(&id).or_else(|| retained.get(&id))
                            {
                                *words = *staged;
                            } else {
                                let resident = self
                                    .entries
                                    .get(&id)
                                    .ok_or("missing resident wave expert")?;
                                words.copy_from_slice(
                                    resident.storage.descriptors(dev).as_flattened(),
                                );
                            }
                            Ok::<_, &'static str>(())
                        })?
                    };
                    let reused = pairs - wave.uploads.len();
                    let fills = retained_fills.min(reused);
                    retained_fills -= fills;
                    self.hits += (reused - fills) as u64;
                    desc
                };
                if let Some(packet) = packet {
                    product_group_counts = packet.groups;
                    (packet.layout.descriptors, packet.layout.indices)
                } else {
                    product_group_counts =
                        wave_packet::embed_groups(wave, routed, &mut desc, grouped_tile)?;
                    dev.put(&desc, &mut scratch.planes)?;
                    dev.put(&wave.pairs, &mut w.tiles)?;
                    (dptr(&scratch.planes, st), dptr(&w.tiles, st))
                }
            } else if let Some(table) = &self.table {
                (
                    dptr(table, st),
                    dptr(&w.ids, st) + (first * size_of::<u32>()) as u64,
                )
            } else {
                let ids = ids.ok_or("paged experts require routed IDs")?;
                let routed = &ids[first..first + pairs];
                let desc = if self.fixed_ids.is_some() {
                    let stage = scratch
                        .shared_upload
                        .as_mut()
                        .ok_or("missing shared EXL3 upload storage")?;
                    if let Some(group) = group {
                        self.staged_group_descriptors(
                            dev,
                            routed,
                            stage,
                            group,
                            slot_bytes,
                            &mut slot_descriptors,
                        )?
                    } else if rows == 1
                        && dev.exl3_decode_slots_for_request
                        && self.decode_slab.is_some()
                    {
                        self.decode_descriptors(dev, routed, stage, &mut scratch.borrowed_decode)?
                    } else {
                        self.staged_descriptors(dev, routed, stage)?
                    }
                } else {
                    self.descriptors(dev, routed)?
                };
                dev.put(&desc, &mut scratch.planes)?;
                (dptr(&scratch.planes, st), 0)
            };
            // Descriptor and pair-map uploads on the compute stream are independent of the cold weights.
            // Join the copy stream immediately before the first kernel that reads the bank.
            if banked && let Some(s) = streams {
                s.before_compute(st)
                    .map_err(|e| format!("wait for expert uploads: {e:?}"))?;
                dev.copy_stream_waves.set(dev.copy_stream_waves.get() + 1);
            }
            let x = dptr(&w.normalized, st) + (start * h * 4) as u64;
            let (gu, act, rotations) = if let Some(tail) = scratch.mix_tail {
                let base = dptr_mut(&mut w.mixed, st);
                let address = |words: usize| base + (words * size_of::<f32>()) as u64;
                (
                    address(tail.gate_up),
                    address(tail.activation),
                    Some((
                        address(tail.rotate_x),
                        address(tail.rotate_y),
                        tail.rotation_words,
                    )),
                )
            } else {
                (dptr_mut(&mut w.gu, st), dptr_mut(&mut w.act, st), None)
            };
            let dn = dptr_mut(&mut w.projection_work, st);
            let weights = (dptr(&w.wts, st) + (first * 4) as u64) as *const f32;
            // Leave the cold weights in the shared slab for every subtile of this wave.
            // Only the descriptor cursor and pair map advance. Mapped down writes retain
            // either the original pair address or its compact output slot.
            for offset in (0..pairs).step_by(tile_pairs) {
                let pairs = (pairs - offset).min(tile_pairs);
                let (desc_ptr, ids_ptr) = if wave.is_some() {
                    (
                        desc_ptr + (offset * 12 * size_of::<u64>()) as u64,
                        ids_ptr + (offset * size_of::<u32>()) as u64,
                    )
                } else {
                    debug_assert_eq!(offset, 0);
                    (desc_ptr, ids_ptr)
                };
                let group_count = product_group_counts
                    .get(offset / tile_pairs)
                    .copied()
                    .unwrap_or(0);
                let mapped_gate_up = wave.is_some() && dev.exl3_mapped_gate_up_for_request && {
                    let (x_words, y_words) = rotations
                        .map_or((scratch.x.len(), scratch.y.len()), |(_, _, words)| {
                            (words, words)
                        });
                    gate_up_panels_fit(pairs, h, f, x_words, y_words)
                };
                let mut apply = |part: i32,
                                 repeat: usize,
                                 k: usize,
                                 n: usize,
                                 stride: usize,
                                 x: u64,
                                 y: u64| {
                    let pk = k.next_multiple_of(128);
                    let pn = n.next_multiple_of(128);
                    let panels = if part == 3 { 2 } else { 1 };
                    let rotation_rows = pairs * panels;
                    let (xh, yh) = match rotations {
                        Some((xh, yh, words))
                            if rotation_rows <= 65535
                                && rotation_rows
                                    .checked_mul(pk.max(pn))
                                    .is_some_and(|n| n <= words) =>
                        {
                            (xh, yh)
                        }
                        Some(_) => return Err("EXL3 routed projection exceeds the mix tail".into()),
                        None => scratch.ptrs(dev, rotation_rows, pk, pn)?,
                    };
                    dev.launches.set(dev.launches.get() + 2);
                    dev.launched("EXL3 routed projection", unsafe {
                        memra_exl3_routed(
                            self.codebook.marker().1,
                            desc_ptr,
                            if part == 2 {
                                compact
                                    .as_ref()
                                    .map_or(ids_ptr, |c| c.index_ptr(c.next_pair))
                            } else {
                                ids_ptr
                            },
                            part,
                            pairs as i32,
                            repeat as i32,
                            pk as i32,
                            pn as i32,
                            k as i32,
                            n as i32,
                            stride as i32,
                            x,
                            xh,
                            yh,
                            y,
                            dev.sp(),
                            i32::from(dev.exl3_options.warp_layout),
                            i32::from(wave.is_some()),
                            group_count,
                        )
                    })
                };
                let _prof_gu0 = if dev.prof_enabled {
                    let _ = dev.sync();
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                if mapped_gate_up || (rows == 1 && dev.exl3_decode_gate_up) {
                    apply(3, top, h, f, 2, x, gu)?;
                    if mapped_gate_up {
                        dev.mapped_gate_up_tiles
                            .set(dev.mapped_gate_up_tiles.get() + 1);
                    }
                } else {
                    apply(0, top, h, f, 2, x, gu)?;
                    apply(1, top, h, f, 2, x, gu + 4)?;
                }
                if let Some(t0) = _prof_gu0 {
                    let _ = dev.sync();
                    dev.prof_gu_ns
                        .set(dev.prof_gu_ns.get() + t0.elapsed().as_nanos() as u64);
                }
                let _psw0 = if dev.prof_enabled {
                    let _ = dev.sync();
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                dev.launched("EXL3 softcapped SwiGLU", unsafe {
                    if wave.is_some() {
                        ffi::memra_ink2g_swiglu_mapped(
                            gu as *const f32,
                            if before { weights } else { std::ptr::null() },
                            decimal(caps.0),
                            decimal(caps.1),
                            act as *mut f32,
                            pairs as i32,
                            f as i32,
                            dev.sp(),
                            ids_ptr as *const u32,
                        )
                    } else {
                        ffi::memra_ink2g_swiglu(
                            gu as *const f32,
                            if before { weights } else { std::ptr::null() },
                            decimal(caps.0),
                            decimal(caps.1),
                            act as *mut f32,
                            pairs as i32,
                            f as i32,
                            dev.sp(),
                        )
                    }
                })?;
                if let Some(t0) = _psw0 {
                    let _ = dev.sync();
                    dev.prof_eswiglu_ns
                        .set(dev.prof_eswiglu_ns.get() + t0.elapsed().as_nanos() as u64);
                }
                let _prof_dn0 = if dev.prof_enabled {
                    let _ = dev.sync();
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                apply(2, 1, f, h, 1, act, dn)?;
                if let Some(t0) = _prof_dn0 {
                    let _ = dev.sync();
                    dev.prof_dn_ns
                        .set(dev.prof_dn_ns.get() + t0.elapsed().as_nanos() as u64);
                }
                if let Some(c) = compact.as_mut() {
                    c.finish_tile(
                        dev,
                        pairs,
                        dn,
                        if before { std::ptr::null() } else { weights },
                        dptr_mut(&mut w.mixed, st),
                        top,
                        h,
                    )?;
                }
                if group_count > 0 {
                    // Count each routed pair once across its three projections.
                    dev.routed_product_pairs
                        .set(dev.routed_product_pairs.get() + pairs as u64);
                    dev.routed_product_groups
                        .set(dev.routed_product_groups.get() + group_count as u64);
                }
            }
            if banked {
                if let Some(s) = streams {
                    s.consumed(cold_wave, st)
                        .map_err(|e| format!("release expert bank: {e:?}"))?;
                }
                cold_wave += 1;
            }
            if wave.is_some() && wave_iter.len() > 0 {
                continue;
            }
            if let Some(c) = &compact {
                debug_assert_eq!(c.next_pair, rows * top);
                debug_assert_eq!(c.folds.len(), 0);
                break;
            }
            if let Some((split, result)) = host_split.zip(pending.as_ref()) {
                split.finish_early(
                    dev,
                    &mut w.projection_work,
                    h,
                    result,
                    self.misses - misses_before,
                )?;
            } else if let Some(split) = host_split {
                split.finish(
                    dev,
                    &mut w.projection_work,
                    self.host,
                    ids.ok_or("missing host split ranks")?,
                    h,
                    f,
                    top,
                    self.codebook,
                    caps,
                )?;
            }
            let reduce_rows = if wave.is_some() { rows } else { count };
            let _psum0 = if dev.prof_enabled {
                let _ = dev.sync();
                Some(std::time::Instant::now())
            } else {
                None
            };
            dev.launched("EXL3 expert sum", unsafe {
                ffi::memra_ink2g_sum(
                    dn as *const f32,
                    if before { std::ptr::null() } else { weights },
                    (dptr_mut(&mut w.mixed, st) + (start * h * 4) as u64) as *mut f32,
                    reduce_rows as i32,
                    top as i32,
                    h as i32,
                    dev.sp(),
                )
            })?;
            if let Some(t0) = _psum0 {
                let _ = dev.sync();
                dev.prof_eswiglu_ns
                    .set(dev.prof_eswiglu_ns.get() + t0.elapsed().as_nanos() as u64);
            }
            start += reduce_rows;
        }
        Ok(())
    }
}

#[cfg(test)]
mod sharding_tests {
    use super::{ExpertMixTail, ExpertShards, gate_up_panels_fit, pair_capacity, rotation_lengths};

    #[test]
    fn mapped_gate_up_respects_both_padded_rotation_buffers_and_row_limit() {
        assert!(gate_up_panels_fit(64, 4608, 2304, 128 * 4608, 128 * 2304));
        assert!(!gate_up_panels_fit(
            64,
            4608,
            2304,
            128 * 4608 - 1,
            128 * 2304
        ));
        assert!(!gate_up_panels_fit(
            64,
            4608,
            2304,
            128 * 4608,
            128 * 2304 - 1
        ));
        assert!(!gate_up_panels_fit(3, 129, 251, 6 * 129, 6 * 256));
        assert!(gate_up_panels_fit(3, 129, 251, 6 * 256, 6 * 256));
        assert!(!gate_up_panels_fit(32768, 1, 1, usize::MAX, usize::MAX));
        assert!(!gate_up_panels_fit(
            1,
            usize::MAX,
            1,
            usize::MAX,
            usize::MAX
        ));
    }

    #[test]
    fn expert_mix_tail_preserves_all_ranked_outputs_and_fits_fused_decode() {
        for (hidden, intermediate, pairs, rotation_rows) in [
            (4608, 2304, 1024, 1024),
            (4608, 2304, 8, 16),
            (129, 259, 37, 37),
        ] {
            let chunk = 3023;
            let t = ExpertMixTail::new(chunk, hidden, intermediate, pairs, rotation_rows).unwrap();
            assert_eq!(t.gate_up, chunk * hidden);
            assert_eq!(t.activation - t.gate_up, pairs * 2 * intermediate);
            assert_eq!(t.rotate_x - t.activation, pairs * intermediate);
            assert_eq!(
                t.rotate_y - t.rotate_x,
                rotation_rows * hidden.max(intermediate).next_multiple_of(128)
            );
            assert!(t.rotate_y + t.rotation_words <= chunk * hidden * 3);
        }
        assert!(ExpertMixTail::new(3023, 4608, 2304, 1728, 1728).is_none());
        assert!(ExpertMixTail::new(1, 4608, 2304, 8, 16).is_none());
        assert!(ExpertMixTail::new(usize::MAX, 2, 1, 1, 1).is_none());
        assert!(ExpertMixTail::new(1, 1, usize::MAX, 2, 2).is_none());
    }
    #[test]
    fn only_rotated_projections_reserve_scratch_and_both_physical_widths_count() {
        assert_eq!(
            rotation_lengths(64, 4608, [].into_iter()).unwrap(),
            [294912; 2]
        );
        assert_eq!(
            rotation_lengths(16, 129, [].into_iter()).unwrap(),
            [4096; 2]
        );
        let dense = [(32, 4608, 200192), (2048, 6272, 3072)];
        assert_eq!(
            rotation_lengths(64, 4608, dense.into_iter()).unwrap(),
            [12845056, 6406144]
        );
        assert!(rotation_lengths(1, usize::MAX, [].into_iter()).is_err());
        assert!(rotation_lengths(1, 128, [(2, 128, usize::MAX)].into_iter()).is_err());
    }
    #[test]
    fn pair_tile_preserves_full_rows_and_fused_decode_geometry() {
        assert_eq!(pair_capacity(4096, 8, 0), 4096);
        assert_eq!(pair_capacity(4096, 8, 256), 256);
        assert_eq!(pair_capacity(4096, 8, 3), 8);
        assert_eq!(pair_capacity(8, 8, 256), 8);
        assert_eq!(pair_capacity(4096, 8, 33) / 8, 4);
    }
    #[test]
    fn fixed_experts_and_one_shared_token_are_charged_exactly_once() {
        let sizes = vec![vec![4, 8], vec![12, 16], vec![20, 24]];
        let ids = vec![vec![1, 0], vec![1], vec![]];
        let plan = ExpertShards::new(ids.clone(), &sizes, 2, 268, vec![0; 3]).unwrap();
        assert_eq!(plan.fixed_bytes, [204, 16, 0]);
        assert_eq!(plan.shared_bytes, 48);
        assert!(ExpertShards::new(ids, &sizes, 2, 267, vec![0; 3]).is_err());
        for bad in [
            vec![vec![0, 0], vec![], vec![]],
            vec![vec![2], vec![], vec![]],
            vec![vec![]],
        ] {
            assert!(ExpertShards::new(bad, &sizes, 2, 268, vec![0; 3]).is_err());
        }
        let full = ExpertShards::new(vec![vec![0, 1]; 3], &sizes, 2, 660, vec![0; 3]).unwrap();
        assert_eq!(full.shared_bytes, 0);
        let ids = vec![vec![1, 0], vec![1], vec![]];
        let slots = vec![0, 1, 1];
        let fits = ExpertShards::new(ids.clone(), &sizes, 2, 304, slots.clone()).unwrap();
        assert_eq!(fits.decode_slot_bytes, [0, 12, 24]);
        assert!(ExpertShards::new(ids.clone(), &sizes, 2, 303, slots).is_err());
        assert!(ExpertShards::new(ids.clone(), &sizes, 2, 660, vec![1, 1, 1]).is_err());
        assert!(ExpertShards::new(ids, &sizes, 2, 660, vec![0, 1]).is_err());
    }
}
