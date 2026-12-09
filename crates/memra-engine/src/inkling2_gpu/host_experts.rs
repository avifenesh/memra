//! CPU/GPU split of a paged Inkling EXL3 bank, with optional live-cache selection on decode.
#![cfg_attr(not(feature = "inkling-host-experts"), allow(dead_code))]
use super::exl3::bytes;
use super::expert_waves::ExpertWave;
use super::*;
use memra_gguf::model_packs::inkling2::exl3::Exl3Expert;
use memra_gguf::safetensors::exl3::{Codebook, Exl3Projection};
use std::time::Instant;

#[repr(C)]
struct Plane {
    trellis: *const u8,
    input_scales: *const u8,
    output_scales: *const u8,
    inputs: i32,
    outputs: i32,
    bits: i32,
}

impl Plane {
    fn from_source(p: &Exl3Projection<'_>, inputs: usize, outputs: usize) -> Result<Self, String> {
        let k = inputs
            .checked_next_multiple_of(128)
            .ok_or("host expert input padding overflow")?;
        let n = outputs
            .checked_next_multiple_of(128)
            .ok_or("host expert output padding overflow")?;
        if (p.inputs, p.outputs) != (inputs, outputs)
            || !(1..=4).contains(&p.bits)
            || k.checked_mul(2) != Some(p.input_scales.len())
            || n.checked_mul(2) != Some(p.output_scales.len())
            || k.checked_mul(n)
                .and_then(|size| size.checked_mul(p.bits))
                .map(|size| size / 8)
                != Some(p.trellis.len())
        {
            return Err("host expert projection differs from the checkpoint layout".into());
        }
        Ok(Self {
            trellis: p.trellis.as_ptr(),
            input_scales: p.input_scales.as_ptr(),
            output_scales: p.output_scales.as_ptr(),
            inputs: k
                .try_into()
                .map_err(|_| "host expert input width overflow")?,
            outputs: n
                .try_into()
                .map_err(|_| "host expert output width overflow")?,
            bits: p.bits as i32,
        })
    }
}

#[repr(C)]
struct Expert {
    gate: Plane,
    up: Plane,
    down: Plane,
    weight: f32,
}

impl Expert {
    fn from_source(
        source: &Exl3Expert<'_>,
        h: usize,
        f: usize,
        weight: f32,
    ) -> Result<Self, String> {
        Ok(Self {
            gate: Plane::from_source(&source.gate, h, f)?,
            up: Plane::from_source(&source.up, h, f)?,
            down: Plane::from_source(&source.down, f, h)?,
            weight,
        })
    }
}

#[cfg(all(
    feature = "inkling-host-experts",
    target_os = "linux",
    target_arch = "x86_64"
))]
#[repr(C)]
struct Assignment {
    expert: i32,
    row: i32,
    weight: f32,
}

#[cfg(all(
    feature = "inkling-host-experts",
    target_os = "linux",
    target_arch = "x86_64"
))]
unsafe extern "C" {
    fn memra_ink2_host_batch_panels(
        experts: *const Expert,
        groups: i32,
        pairs: *const Assignment,
        count: i32,
        input: *const f32,
        rows: i32,
        hidden: i32,
        intermediate: i32,
        mul1: i32,
        threads: i32,
        width: i32,
        gate_cap: f32,
        up_cap: f32,
        output: *mut f32,
        panels: i32,
    ) -> i32;
    fn memra_ink2_host_experts_panels(
        experts: *const Expert,
        count: i32,
        input: *const f32,
        mul1: i32,
        threads: i32,
        gate_cap: f32,
        up_cap: f32,
        output: *mut f32,
        logical_hidden: i32,
        logical_intermediate: i32,
        panels: i32,
    ) -> i32;
}

pub(super) fn available() -> bool {
    #[cfg(all(
        feature = "inkling-host-experts",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(
        feature = "inkling-host-experts",
        target_os = "linux",
        target_arch = "x86_64"
    )))]
    {
        false
    }
}

fn evaluate(
    experts: &[Expert],
    input: &[f32],
    code: Codebook,
    caps: (f32, f32),
    output: &mut [f32],
    intermediate: usize,
    paired_columns: bool,
) -> Result<(), String> {
    #[cfg(all(
        feature = "inkling-host-experts",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    {
        // Each descriptor borrows the still-live checkpoint and each native output owns one input-width row.
        let rc = unsafe {
            memra_ink2_host_experts_panels(
                experts.as_ptr(),
                experts.len() as i32,
                input.as_ptr(),
                i32::from(code == Codebook::Mul1),
                8,
                caps.0,
                caps.1,
                output.as_mut_ptr(),
                i32::try_from(input.len()).map_err(|_| "host expert input width overflow")?,
                i32::try_from(intermediate)
                    .map_err(|_| "host expert intermediate width overflow")?,
                if paired_columns { 2 } else { 1 },
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("EXL3 host expert status {rc}"))
        }
    }
    #[cfg(not(all(
        feature = "inkling-host-experts",
        target_os = "linux",
        target_arch = "x86_64"
    )))]
    {
        let _ = (
            experts,
            input,
            code,
            caps,
            output,
            intermediate,
            paired_columns,
        );
        Err("build Memra with inkling-host-experts on an AVX-512 Linux host".into())
    }
}

/// A frozen per-layer estimate of the weight bytes avoided by each CPU expert. The layout
/// digest binds the byte estimates to all physical expert IDs in the loaded checkpoint.
pub struct Exl3HostPriorities {
    pub(super) expected_upload_bytes: Vec<Vec<u32>>,
    pub file_sha256: String,
}

impl Exl3HostPriorities {
    pub fn configured(
        weights: &memra_gguf::model_packs::inkling2::exl3::Exl3TextWeights<'_>,
        ranks: usize,
    ) -> Result<Option<Self>, String> {
        use sha2::{Digest, Sha256};
        let Some(path) =
            std::env::var_os("MEMRA_INKLING_EXL3_HOST_PRIORITY_FILE").filter(|_| ranks > 0)
        else {
            return Ok(None);
        };
        let contents = std::fs::read(&path)
            .map_err(|e| format!("reading EXL3 host priorities {path:?}: {e}"))?;
        let mut document: serde_json::Value = serde_json::from_slice(&contents)
            .map_err(|e| format!("invalid EXL3 host priorities: {e}"))?;
        let scores_json = document
            .get_mut("expected_upload_bytes")
            .ok_or("missing EXL3 host priority byte estimates")?
            .take();
        let expected_upload_bytes: Vec<Vec<u32>> = serde_json::from_value(scores_json)
            .map_err(|e| format!("invalid host priority byte estimates: {e}"))?;
        if expected_upload_bytes.len() != weights.experts.len() {
            return Err("EXL3 host priority layer count differs from checkpoint".into());
        }
        let mut layout = Sha256::new();
        for (scores, bank) in expected_upload_bytes.iter().zip(&weights.experts) {
            if scores.len() != bank.len() {
                return Err("EXL3 host priority expert count differs from checkpoint".into());
            }
            for expert in bank {
                layout.update((bytes(expert) as u64).to_le_bytes());
            }
        }
        if document["layout_sha256"].as_str() != Some(format!("{:x}", layout.finalize()).as_str()) {
            return Err("EXL3 host priority payload layout differs from checkpoint".into());
        }
        Ok(Some(Self {
            expected_upload_bytes,
            file_sha256: format!("{:x}", Sha256::digest(contents)),
        }))
    }
}

pub(super) struct HostOutput {
    output: Vec<f32>,
    slots: Vec<usize>,
    started: Instant,
    finished: Instant,
}

pub(super) enum WorkerOutput {
    One(HostOutput),
    Prefill(Vec<HostOutput>),
}

pub(super) type HostResult = std::sync::mpsc::Receiver<Result<WorkerOutput, String>>;

#[derive(Clone, Copy)]
pub(super) struct HostBatchConfig {
    width: usize,
    capacity: usize,
    single_call_limit: Option<usize>,
    expert_order: bool,
}

impl HostBatchConfig {
    const MAX_ROWS: usize = 16;

    fn for_request(dev: &Dev, top: usize) -> Self {
        Self {
            width: dev.exl3_options.host_batch_width,
            capacity: (Self::MAX_ROWS * dev.exl3_options.host_expert_ranks.min(top)).min(128),
            single_call_limit: dev.host_prefill_overlap.and_then(|s| s.single_call_limit),
            expert_order: dev.host_prefill_expert_batches
                && dev.host_prefill_max_uses.is_some_and(|uses| uses > 0),
        }
    }

    fn for_complete_layer(mut self, pairs: usize) -> Self {
        let limit = self
            .single_call_limit
            .unwrap_or(if self.capacity == 2 * Self::MAX_ROWS {
                64
            } else {
                self.capacity
            });
        if self.expert_order && pairs <= limit {
            self.capacity = self.capacity.max(limit);
        }
        self
    }
}

pub(super) struct HostSplit {
    pub(super) prediction: Option<super::prefill_host_budget::Prediction>,
    paired_columns: bool,
    ranks: Vec<Vec<usize>>,
    input: Vec<f32>,
    weights: Vec<f32>,
}

// Keep at least one rank on the GPU. An eligible rank's byte size comes from its original
// checkpoint planes, so neither admission order nor batching changes the numerical program.
// On equal payloads, leave earlier router ranks on the GPU. Repeated calls then reuse their cached weights.
fn split_row(
    ids: &[u32],
    is_resident: impl Fn(u32) -> bool,
    limit: usize,
    gpu_miss_floor: usize,
    sizes: impl Fn(u32) -> Option<usize>,
) -> Vec<usize> {
    let mut candidates = Vec::new();
    let mut misses = 0usize;
    for (rank, &id) in ids.iter().enumerate() {
        if !is_resident(id) {
            misses += 1;
            if let Some(size) = sizes(id) {
                candidates.push(std::cmp::Reverse((size, rank)));
            }
        }
    }
    candidates.sort_unstable();
    candidates.truncate(
        limit
            .min(ids.len().saturating_sub(1))
            .min(misses.saturating_sub(gpu_miss_floor)),
    );
    let mut ranks: Vec<_> = candidates
        .into_iter()
        .map(|std::cmp::Reverse((_, rank))| rank)
        .collect();
    ranks.sort_unstable();
    ranks
}

// A shared expert avoids one upload only when both rows assign it to the CPU.
// For each possible shared count, the largest remaining distinct payloads in
// each row maximize the saved bytes. Prefer fewer CPU ranks on an equal saving.
fn split_pair(
    rows: [&[u32]; 2],
    is_resident: impl Fn(u32) -> bool,
    limit: usize,
    sizes: impl Fn(u32) -> Option<usize>,
) -> Vec<Vec<usize>> {
    let limit = limit.min(rows[0].len().saturating_sub(1));
    let mut exclusive = [Vec::new(), Vec::new()];
    let mut common = Vec::new();
    for (side, row) in rows.iter().enumerate() {
        for (rank, &id) in row.iter().enumerate() {
            if is_resident(id) {
                continue;
            }
            let Some(bytes) = sizes(id) else { continue };
            if let Some(other) = rows[1 - side].iter().position(|&e| e == id) {
                if side == 0 {
                    common.push(((bytes, rank + other, id), [rank, other]));
                }
            } else {
                exclusive[side].push((bytes, rank));
            }
        }
        exclusive[side].sort_unstable_by(|a, b| b.cmp(a));
    }
    common.sort_unstable_by(|a, b| b.cmp(a));
    let mut best_count = 0;
    let mut best = (0usize, std::cmp::Reverse(usize::MAX));
    for count in 0..=limit.min(common.len()) {
        let shared_bytes: usize = common[..count].iter().map(|((bytes, _, _), _)| bytes).sum();
        let distinct = exclusive.iter().flat_map(|r| r.iter().take(limit - count));
        let key = (
            shared_bytes + distinct.clone().map(|&(bytes, _)| bytes).sum::<usize>(),
            std::cmp::Reverse(2 * count + distinct.count()),
        );
        if key > best {
            best_count = count;
            best = key;
        }
    }
    (0..2)
        .map(|side| {
            let mut ranks: Vec<_> = common[..best_count]
                .iter()
                .map(|(_, r)| r[side])
                .chain(
                    exclusive[side]
                        .iter()
                        .take(limit - best_count)
                        .map(|&(_, rank)| rank),
                )
                .collect();
            ranks.sort_unstable();
            ranks
        })
        .collect()
}

impl HostSplit {
    fn output_fits(&self, hidden: usize, limit: u64) -> bool {
        self.ranks
            .iter()
            .try_fold(0usize, |n, row| n.checked_add(row.len()))
            .and_then(|pairs| pairs.checked_mul(hidden))
            .and_then(|words| words.checked_mul(size_of::<f32>()))
            .is_some_and(|bytes| bytes > 0 && bytes as u128 <= u128::from(limit))
    }

    #[cfg(feature = "inkling-host-experts")]
    pub(super) fn early_prefill_config(
        &self,
        dev: &Dev,
        hidden: usize,
        top: usize,
    ) -> Option<HostBatchConfig> {
        let limit = dev.host_prefill_overlap?.output_bytes;
        (cfg!(all(target_os = "linux", target_arch = "x86_64"))
            && self.ranks.len() > 1
            && dev.host_prefill_max_uses.is_some_and(|uses| uses > 0)
            && dev.exl3_options.host_batch_width > 0
            && self.output_fits(hidden, limit.get()))
        .then(|| HostBatchConfig::for_request(dev, top))
    }

    #[cfg(all(
        feature = "inkling-host-experts",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compute_batches(
        &self,
        host: &[Exl3Expert<'_>],
        ids: &[u32],
        h: usize,
        f: usize,
        top: usize,
        code: Codebook,
        caps: (f32, f32),
        config: HostBatchConfig,
        mut publish: impl FnMut(HostOutput) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.ranks.len() > HostBatchConfig::MAX_ROWS && config.expert_order {
            for slots in super::host_pair_batches::by_expert(
                &self.ranks,
                ids,
                top,
                host.len(),
                config.capacity,
            )? {
                publish(self.compute_slots(
                    slots,
                    None,
                    config.width,
                    host,
                    ids,
                    h,
                    f,
                    top,
                    code,
                    caps,
                )?)?;
            }
        } else {
            for (chunk, rows) in self.ranks.chunks(HostBatchConfig::MAX_ROWS).enumerate() {
                if !rows.iter().all(Vec::is_empty) {
                    publish(self.compute_batch(
                        chunk * HostBatchConfig::MAX_ROWS,
                        rows,
                        config.width,
                        host,
                        ids,
                        h,
                        f,
                        top,
                        code,
                        caps,
                    )?)?;
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "inkling-host-experts")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_worker(
        &self,
        host: &[Exl3Expert<'_>],
        ids: &[u32],
        h: usize,
        f: usize,
        top: usize,
        code: Codebook,
        caps: (f32, f32),
        width: usize,
        prefill: Option<HostBatchConfig>,
    ) -> Result<WorkerOutput, String> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(config) = prefill {
            // This worker publishes only after the complete layer is ready.
            let pairs = self.ranks.iter().map(Vec::len).sum();
            let config = config.for_complete_layer(pairs);
            let mut panels = Vec::new();
            self.compute_batches(host, ids, h, f, top, code, caps, config, |output| {
                panels.push(output);
                Ok(())
            })?;
            return Ok(WorkerOutput::Prefill(panels));
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = prefill;
        self.compute_early(host, ids, h, f, top, code, caps, width)
            .map(WorkerOutput::One)
    }
    pub(super) fn choose_chunk(
        &mut self,
        ids: &[u32],
        top: usize,
        rank_limit: usize,
        width: usize,
        costs: &[host_chunk_plan::ExpertCost],
        cache: &host_chunk_plan::CacheState<'_>,
    ) -> Option<host_chunk_plan::Choice> {
        if top > u64::BITS as usize {
            return None;
        }
        let baseline = self
            .ranks
            .iter()
            .map(|row| row.iter().fold(0u64, |mask, rank| mask | (1 << rank)))
            .collect();
        let choice = host_chunk_plan::choose(
            ids,
            top,
            rank_limit.min(top - 1),
            width,
            costs,
            cache,
            baseline,
        )?;
        if choice.grouped {
            for (ranks, &mask) in self.ranks.iter_mut().zip(&choice.ranks) {
                ranks.clear();
                ranks.extend((0..top).filter(|rank| mask & (1 << rank) != 0));
            }
        }
        Some(choice)
    }

    fn upload_results(
        dev: &Dev,
        dst: &mut CudaSlice<f32>,
        output: &[f32],
        h: usize,
        positions: impl ExactSizeIterator<Item = usize>,
    ) -> Result<(), String> {
        if h == 0 || positions.len().checked_mul(h) != Some(output.len()) {
            return Err("host expert rank output length mismatch".into());
        }
        let upload = Instant::now();
        for (slot, values) in positions.zip(output.chunks_exact(h)) {
            let offset = slot * h;
            let mut target = dst
                .try_slice_mut(offset..offset + h)
                .ok_or("host expert result exceeds device workspace")?;
            dev.st
                .memcpy_htod(values, &mut target)
                .map_err(|e| format!("uploading host expert rank: {e:?}"))?;
        }
        dev.host_expert_upload_submit_ns
            .set(dev.host_expert_upload_submit_ns.get() + upload.elapsed().as_nanos() as u64);
        dev.host_expert_output_bytes
            .set(dev.host_expert_output_bytes.get() + std::mem::size_of_val(output) as u64);
        dev.host_expert_pairs
            .set(dev.host_expert_pairs.get() + (output.len() / h) as u64);
        dev.host_expert_waves.set(dev.host_expert_waves.get() + 1);
        Ok(())
    }

    #[cfg(all(
        feature = "inkling-host-experts",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compute_batch(
        &self,
        start: usize,
        rows: &[Vec<usize>],
        width: usize,
        host: &[Exl3Expert<'_>],
        ids: &[u32],
        h: usize,
        f: usize,
        top: usize,
        code: Codebook,
        caps: (f32, f32),
    ) -> Result<HostOutput, String> {
        let slots = rows
            .iter()
            .enumerate()
            .flat_map(|(offset, ranks)| {
                ranks.iter().map(move |&rank| (start + offset) * top + rank)
            })
            .collect();
        self.compute_slots(
            slots,
            Some(start..start + rows.len()),
            width,
            host,
            ids,
            h,
            f,
            top,
            code,
            caps,
        )
    }

    #[cfg(all(
        feature = "inkling-host-experts",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compute_slots(
        &self,
        slots: Vec<usize>,
        span: Option<std::ops::Range<usize>>,
        width: usize,
        host: &[Exl3Expert<'_>],
        ids: &[u32],
        h: usize,
        f: usize,
        top: usize,
        code: Codebook,
        caps: (f32, f32),
    ) -> Result<HostOutput, String> {
        let mut groups = std::collections::HashMap::new();
        let mut sources = Vec::new();
        let mut assignments = Vec::with_capacity(slots.len());
        let mut packed = Vec::new();
        let mut packed_rows = std::collections::HashMap::new();
        if span.is_none() {
            packed.reserve(slots.len() * h);
        }
        for &slot in &slots {
            let id = ids[slot];
            let group = match groups.entry(id) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let index = sources.len() as i32;
                    sources.push(Expert::from_source(&host[id as usize], h, f, 1.0)?);
                    *entry.insert(index)
                }
            };
            let row = slot / top;
            let local_row = match &span {
                Some(range) => row - range.start,
                None => *packed_rows.entry(row).or_insert_with(|| {
                    let index = packed.len() / h;
                    packed.extend_from_slice(&self.input[row * h..(row + 1) * h]);
                    index
                }),
            };
            assignments.push(Assignment {
                expert: group,
                row: local_row as i32,
                weight: self.weights.get(slot).copied().unwrap_or(1.0),
            });
        }
        let input = match span {
            Some(range) => &self.input[range.start * h..range.end * h],
            None => packed.as_slice(),
        };
        let mut output = vec![0.0; slots.len() * h];
        let compute = Instant::now();
        // Source slices and all row, assignment and destination buffers outlive the call.
        let rc = unsafe {
            memra_ink2_host_batch_panels(
                sources.as_ptr(),
                sources.len() as i32,
                assignments.as_ptr(),
                assignments.len() as i32,
                input.as_ptr(),
                (input.len() / h) as i32,
                i32::try_from(h).map_err(|_| "host hidden width overflow")?,
                i32::try_from(f).map_err(|_| "host intermediate width overflow")?,
                i32::from(code == Codebook::Mul1),
                8,
                width as i32,
                caps.0,
                caps.1,
                output.as_mut_ptr(),
                if self.paired_columns { 2 } else { 1 },
            )
        };
        if rc != 0 {
            return Err(format!("EXL3 batched host expert status {rc}"));
        }
        Ok(HostOutput {
            output,
            slots,
            started: compute,
            finished: Instant::now(),
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan(
        dev: &Dev,
        w: &Work,
        host: &[Exl3Expert<'_>],
        is_resident: impl Fn(u32) -> bool,
        joint_retained: bool,
        priority: &[u32],
        staged_sizes: Option<&[usize]>,
        ids: &[u32],
        rows: usize,
        top: usize,
        hidden: usize,
        before: bool,
    ) -> Result<Option<Self>, String> {
        if top <= 1 {
            return Ok(None);
        }
        if !available() {
            return Err(
                "EXL3 host ranks require AVX-512 VNNI and the inkling-host-experts build".into(),
            );
        }
        let pairs = rows.checked_mul(top).ok_or("host split pair overflow")?;
        let ids = ids.get(..pairs).ok_or("missing host split routes")?;
        if ids.iter().any(|&id| id as usize >= host.len()) {
            return Err("host split expert ID out of range".into());
        }
        let cost = |id: u32| {
            let expert = &host[id as usize];
            [&expert.gate, &expert.up, &expert.down]
                .iter()
                .all(|p| (1..=4).contains(&p.bits))
                .then(|| {
                    priority
                        .get(id as usize)
                        .map_or_else(|| bytes(expert), |&score| score as usize)
                })
        };
        let mut prediction = None;
        let ranks: Vec<_> = if let Some(max_uses) = dev.host_prefill_max_uses {
            let mut ranks = super::expert_waves::whole_cold_ranks(
                ids,
                host.len(),
                top,
                dev.exl3_options.host_expert_ranks,
                max_uses,
                |id| if is_resident(id) { None } else { cost(id) },
            )?;
            // The cost model prices one weight upload per grant. Retained slots and
            // larger, row-wise grants use their original admission policy.
            if let Some(sizes) = staged_sizes
                && (dev.host_prefill_cpu_bytes_per_pair.is_some()
                    || dev.host_prefill_visit_profile.is_some())
                && rows > 1
                && pairs <= 65535
                && dev.exl3_expert_major_for_request
                && dev.exl3_prompt_retention.is_none()
                && !dev.exl3_joint_decode_retention
            {
                let result_bytes = hidden
                    .checked_mul(size_of::<f32>())
                    .ok_or("host result size overflow")?;
                if let Some(profile) = dev.host_prefill_visit_profile.as_ref() {
                    prediction = super::prefill_host_budget::assign(
                        &mut ranks,
                        ids,
                        top,
                        sizes,
                        result_bytes,
                        dev.host_prefill_cpu_bytes_per_pair,
                        Some(profile),
                        |id| {
                            let expert = &host[id];
                            (expert.gate.bits == expert.up.bits
                                && expert.up.bits == expert.down.bits)
                                .then(|| u8::try_from(expert.gate.bits).ok())
                                .flatten()
                        },
                    )?;
                } else if let Some(cost) = dev.host_prefill_cpu_bytes_per_pair {
                    super::prefill_host_budget::trim(
                        &mut ranks,
                        ids,
                        top,
                        sizes,
                        result_bytes,
                        cost,
                    )?;
                }
            }
            ranks
        } else if joint_retained
            && rows == 2
            && priority.is_empty()
            && dev.exl3_gpu_miss_floor_for_call == 0
        {
            let (first, second) = ids.split_at(top);
            split_pair(
                [first, second],
                &is_resident,
                dev.exl3_options.host_expert_ranks,
                cost,
            )
        } else {
            ids.chunks_exact(top)
                .map(|row| {
                    split_row(
                        row,
                        &is_resident,
                        dev.exl3_options.host_expert_ranks,
                        dev.exl3_gpu_miss_floor_for_call,
                        cost,
                    )
                })
                .collect()
        };
        if ranks.iter().all(Vec::is_empty) {
            return Ok(None);
        }
        let start = Instant::now();
        let input = dev.down(
            &w.normalized,
            0,
            rows.checked_mul(hidden).ok_or("host input size overflow")?,
        )?;
        let weights = if before {
            dev.down(&w.wts, 0, pairs)?
        } else {
            Vec::new()
        };
        dev.host_expert_readback_ns
            .set(dev.host_expert_readback_ns.get() + start.elapsed().as_nanos() as u64);
        dev.host_expert_input_bytes.set(
            dev.host_expert_input_bytes.get()
                + ((input.len() + weights.len()) * size_of::<f32>()) as u64,
        );
        Ok(Some(HostSplit {
            prediction,
            paired_columns: dev.exl3_options.host_paired_columns,
            ranks,
            input,
            weights,
        }))
    }

    pub(super) fn device_waves(
        &self,
        top: usize,
        rows_per_wave: usize,
    ) -> Result<Vec<ExpertWave>, String> {
        let mut waves = Vec::new();
        for (batch, rows) in self.ranks.chunks(rows_per_wave).enumerate() {
            let mut wave = ExpertWave::default();
            for (offset, host) in rows.iter().enumerate() {
                let first = (batch * rows_per_wave + offset) * top;
                for rank in 0..top {
                    if !host.contains(&rank) {
                        wave.pairs.push(
                            u32::try_from(first + rank)
                                .map_err(|_| "host split pair index overflow")?,
                        );
                    }
                }
            }
            waves.push(wave);
        }
        Ok(waves)
    }

    pub(super) fn device_pairs(&self, top: usize) -> Result<Vec<u32>, &'static str> {
        let mut pairs = Vec::new();
        for (row, host) in self.ranks.iter().enumerate() {
            for rank in 0..top {
                if !host.contains(&rank) {
                    pairs.push(
                        u32::try_from(row * top + rank)
                            .map_err(|_| "too many routed device pairs")?,
                    );
                }
            }
        }
        Ok(pairs)
    }

    #[cfg(feature = "inkling-host-experts")]
    pub(super) fn needs_device_upload(
        &self,
        ids: &[u32],
        top: usize,
        cached: impl Fn(u32) -> bool,
    ) -> bool {
        self.ranks
            .iter()
            .zip(ids.chunks_exact(top))
            .any(|(host, row)| {
                row.iter()
                    .enumerate()
                    .any(|(rank, &id)| !host.contains(&rank) && !cached(id))
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_row(
        &self,
        row: usize,
        host: &[Exl3Expert<'_>],
        ids: &[u32],
        h: usize,
        f: usize,
        top: usize,
        code: Codebook,
        caps: (f32, f32),
        descriptors: &mut Vec<Expert>,
        output: &mut [f32],
    ) -> Result<(Instant, Instant), String> {
        descriptors.clear();
        for &rank in &self.ranks[row] {
            let pair = row * top + rank;
            let e = &host[ids[pair] as usize];
            descriptors.push(Expert::from_source(
                e,
                h,
                f,
                self.weights.get(pair).copied().unwrap_or(1.0),
            )?);
        }
        let compute = Instant::now();
        evaluate(
            descriptors,
            &self.input[row * h..(row + 1) * h],
            code,
            caps,
            output,
            f,
            self.paired_columns && self.ranks.len() == 1,
        )?;
        Ok((compute, Instant::now()))
    }

    #[cfg(feature = "inkling-host-experts")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_early(
        &self,
        host: &[Exl3Expert<'_>],
        ids: &[u32],
        h: usize,
        f: usize,
        top: usize,
        code: Codebook,
        caps: (f32, f32),
        batch_width: usize,
    ) -> Result<HostOutput, String> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if self.ranks.len() == 2 && batch_width > 0 {
            return self.compute_batch(
                0,
                &self.ranks,
                batch_width,
                host,
                ids,
                h,
                f,
                top,
                code,
                caps,
            );
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = batch_width;
        let [ranks] = self.ranks.as_slice() else {
            return Err("unsupported early host expert batch".into());
        };
        let mut output = vec![0.0; h * ranks.len()];
        let mut descriptors = Vec::with_capacity(ranks.len());
        let (started, finished) = self.compute_row(
            0,
            host,
            ids,
            h,
            f,
            top,
            code,
            caps,
            &mut descriptors,
            &mut output,
        )?;
        Ok(HostOutput {
            output,
            slots: ranks.clone(),
            started,
            finished,
        })
    }

    pub(super) fn finish_early(
        &self,
        dev: &Dev,
        dst: &mut CudaSlice<f32>,
        h: usize,
        result: &HostResult,
        gpu_misses: u64,
    ) -> Result<(), String> {
        let join = Instant::now();
        let completed = result
            .recv()
            .map_err(|_| "host expert worker disconnected")??;
        let joined = Instant::now();
        let panels = match &completed {
            WorkerOutput::One(row) => std::slice::from_ref(row),
            WorkerOutput::Prefill(rows) => rows.as_slice(),
        };
        let compute: u64 = panels
            .iter()
            .map(|row| (row.finished - row.started).as_nanos() as u64)
            .sum();
        dev.host_expert_compute_ns
            .set(dev.host_expert_compute_ns.get() + compute);
        let mut timing = dev.host_overlap.get();
        let before_join: u64 = panels
            .iter()
            .map(|row| {
                row.finished
                    .min(join)
                    .saturating_duration_since(row.started)
                    .as_nanos() as u64
            })
            .sum();
        let wait = (joined - join).as_nanos() as u64;
        timing.calls += 1;
        timing.before_join_ns += before_join;
        timing.join_wait_ns += wait;
        let bucket = &mut timing.by_misses[gpu_misses.min(3) as usize];
        bucket.calls += 1;
        bucket.compute_ns += compute;
        bucket.before_join_ns += before_join;
        bucket.join_wait_ns += wait;
        dev.host_overlap.set(timing);
        if self.ranks.len() > 1 {
            dev.host_expert_batch_calls
                .set(dev.host_expert_batch_calls.get() + panels.len() as u64);
        }
        for panel in panels {
            Self::upload_results(dev, dst, &panel.output, h, panel.slots.iter().copied())?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        &self,
        dev: &Dev,
        dst: &mut CudaSlice<f32>,
        host: &[Exl3Expert<'_>],
        ids: &[u32],
        h: usize,
        f: usize,
        top: usize,
        code: Codebook,
        caps: (f32, f32),
    ) -> Result<(), String> {
        #[cfg(all(
            feature = "inkling-host-experts",
            target_os = "linux",
            target_arch = "x86_64"
        ))]
        if self.ranks.len() > 1 && dev.exl3_options.host_batch_width > 0 {
            return self.compute_batches(
                host,
                ids,
                h,
                f,
                top,
                code,
                caps,
                HostBatchConfig::for_request(dev, top),
                |result| {
                    dev.host_expert_compute_ns.set(
                        dev.host_expert_compute_ns.get()
                            + (result.finished - result.started).as_nanos() as u64,
                    );
                    dev.host_expert_batch_calls
                        .set(dev.host_expert_batch_calls.get() + 1);
                    Self::upload_results(dev, dst, &result.output, h, result.slots.into_iter())
                },
            );
        }
        let mut output = vec![0.0; h * dev.exl3_options.host_expert_ranks];
        let mut descriptors = Vec::with_capacity(dev.exl3_options.host_expert_ranks);
        for (row, ranks) in self.ranks.iter().enumerate() {
            if ranks.is_empty() {
                continue;
            }
            let (start, end) = self.compute_row(
                row,
                host,
                ids,
                h,
                f,
                top,
                code,
                caps,
                &mut descriptors,
                &mut output[..h * ranks.len()],
            )?;
            dev.host_expert_compute_ns
                .set(dev.host_expert_compute_ns.get() + (end - start).as_nanos() as u64);
            Self::upload_results(
                dev,
                dst,
                &output[..h * ranks.len()],
                h,
                ranks.iter().map(|rank| row * top + rank),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn complete_layer_widens_only_expert_ordered_calls_that_fit() {
        let original = super::HostBatchConfig {
            width: 4,
            capacity: 32,
            expert_order: true,
            single_call_limit: None,
        };
        assert_eq!(original.for_complete_layer(64).capacity, 64);
        assert_eq!(original.for_complete_layer(65).capacity, 32);
        let wide = super::HostBatchConfig {
            single_call_limit: Some(128),
            ..original
        };
        for pairs in [65, 94, 96, 128] {
            assert_eq!(wide.for_complete_layer(pairs).capacity, 128);
        }
        assert_eq!(wide.for_complete_layer(129).capacity, 32);
        let row_order = super::HostBatchConfig {
            expert_order: false,
            ..wide
        };
        assert_eq!(row_order.for_complete_layer(94).capacity, 32);
        let different_ranks = super::HostBatchConfig {
            capacity: 16,
            ..original
        };
        assert_eq!(different_ranks.for_complete_layer(50).capacity, 16);
    }

    use super::{split_pair, split_row};

    #[test]
    fn prefill_overlap_prices_all_selected_output_rows_and_checks_overflow() {
        let split = super::HostSplit {
            prediction: None,
            paired_columns: false,
            ranks: vec![vec![0, 3], vec![], vec![2]],
            input: vec![],
            weights: vec![],
        };
        assert!(split.output_fits(4608, 3 * 4608 * 4));
        assert!(!split.output_fits(4608, 3 * 4608 * 4 - 1));
        assert!(!split.output_fits(usize::MAX, u64::MAX));
        assert!(!split.output_fits(0, u64::MAX));
    }

    #[cfg(all(
        feature = "inkling-host-experts",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    #[test]
    #[ignore = "runs the native host expert kernel"]
    fn early_prefill_preserves_all_panels_and_original_rank_slots() {
        use super::{
            Codebook, Exl3Expert, Exl3Projection, HostBatchConfig, HostSplit, WorkerOutput,
        };
        use crate::inkling2_gpu::host_worker::HostWorker;

        let (rows, h, top) = (48, 128, 4);
        let scales = [0_u8, 60].repeat(h);
        let trellises: Vec<Vec<u8>> = (0..3)
            .map(|seed| {
                (0..h * h / 4)
                    .map(|i| (17 * i + 37 * seed + i / 13) as u8)
                    .collect()
            })
            .collect();
        let experts: Vec<_> = trellises
            .iter()
            .map(|trellis| {
                let plane = || Exl3Projection {
                    codebook: Codebook::Mul1,
                    inputs: h,
                    outputs: h,
                    bits: 2,
                    trellis,
                    input_scales: &scales,
                    output_scales: &scales,
                };
                Exl3Expert {
                    gate: plane(),
                    up: plane(),
                    down: plane(),
                    upload_span: None,
                    upload_runs: None,
                }
            })
            .collect();
        let ids: Vec<_> = (0..rows * top)
            .map(|slot| (slot % experts.len()) as u32)
            .collect();
        let mut split = HostSplit {
            prediction: None,
            paired_columns: true,
            ranks: (0..rows)
                .map(|row| {
                    if (16..32).contains(&row) {
                        vec![]
                    } else {
                        vec![0, 2]
                    }
                })
                .collect(),
            input: (0..rows * h)
                .map(|i| ((i % 29) as f32 - 14.0) / 64.0)
                .collect(),
            weights: Vec::new(),
        };
        let expected_slots: Vec<_> = split
            .ranks
            .iter()
            .enumerate()
            .flat_map(|(row, ranks)| ranks.iter().map(move |&rank| row * top + rank))
            .collect();
        let worker = HostWorker::default();
        for weighted in [false, true] {
            if weighted {
                split.weights = (0..rows * top)
                    .map(|i| ((i % 12) + 1) as f32 / 16.0)
                    .collect();
            }
            for expert_order in [false, true] {
                let config = HostBatchConfig {
                    width: 4,
                    capacity: 32,
                    single_call_limit: None,
                    expert_order,
                };
                let mut direct = Vec::new();
                let caps = (4.0, 25.0);
                split
                    .compute_batches(
                        &experts,
                        &ids,
                        h,
                        h,
                        top,
                        Codebook::Mul1,
                        caps,
                        config,
                        |panel| {
                            direct.push(panel);
                            Ok(())
                        },
                    )
                    .unwrap();
                let collected = worker
                    .run(
                        || {
                            split.compute_worker(
                                &experts,
                                &ids,
                                h,
                                h,
                                top,
                                Codebook::Mul1,
                                caps,
                                4,
                                Some(config),
                            )
                        },
                        |result| result.recv().unwrap(),
                    )
                    .unwrap()
                    .unwrap();
                let WorkerOutput::Prefill(early) = collected else {
                    panic!("expected prefill panels")
                };
                assert!(direct.len() >= 2);
                assert_eq!(early.len(), if expert_order { 1 } else { direct.len() });
                let by_slot = |panels: &[super::HostOutput]| {
                    let mut outputs = std::collections::BTreeMap::new();
                    for panel in panels {
                        assert_eq!(panel.output.len(), panel.slots.len() * h);
                        assert!(panel.output.iter().all(|value| value.is_finite()));
                        assert!(panel.output.iter().any(|&value| value != 0.0));
                        for (&slot, row) in panel.slots.iter().zip(panel.output.chunks_exact(h)) {
                            let bits: Vec<_> = row.iter().map(|value| value.to_bits()).collect();
                            assert!(outputs.insert(slot, bits).is_none());
                        }
                    }
                    outputs
                };
                let early = by_slot(&early);
                assert_eq!(early, by_slot(&direct));
                assert_eq!(early.keys().copied().collect::<Vec<_>>(), expected_slots);
            }
        }
    }

    #[cfg(feature = "inkling-host-experts")]
    #[test]
    fn upload_overlap_checks_only_gpu_owned_experts_across_both_rows() {
        let split = super::HostSplit {
            prediction: None,
            paired_columns: false,
            ranks: vec![vec![0, 2], vec![1]],
            input: vec![],
            weights: vec![],
        };
        let ids = [9, 4, 3, 8, 4, 9, 8, 7];
        assert!(!split.needs_device_upload(&ids, 4, |id| [4, 7, 8].contains(&id)));
        assert!(split.needs_device_upload(&ids, 4, |id| [4, 8].contains(&id)));
        assert!(split.needs_device_upload(&ids, 4, |id| [7, 8].contains(&id)));
    }

    #[cfg(all(
        feature = "inkling-host-experts",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    #[test]
    #[ignore = "requires an AVX-512 host expert worker"]
    fn early_joint_host_batch_matches_independent_rows_in_original_rank_slots() {
        use super::{Codebook, Exl3Expert, Exl3Projection, HostSplit};
        assert!(super::available());
        let h = 128;
        let top = 4;
        let scales = [0u8, 60].repeat(h);
        let trellises: Vec<Vec<u8>> = (0..3)
            .map(|expert| {
                (0..h * h / 4)
                    .map(|i| ((17 * i + 37 * expert + i / 13) & 255) as u8)
                    .collect()
            })
            .collect();
        for code in [Codebook::Mcg, Codebook::Mul1] {
            let experts: Vec<_> = trellises
                .iter()
                .map(|trellis| {
                    let plane = || Exl3Projection {
                        codebook: code,
                        inputs: h,
                        outputs: h,
                        bits: 2,
                        trellis,
                        input_scales: &scales,
                        output_scales: &scales,
                    };
                    Exl3Expert {
                        gate: plane(),
                        up: plane(),
                        down: plane(),
                        upload_span: None,
                        upload_runs: None,
                    }
                })
                .collect();
            let ids = [0, 0, 0, 0, 1, 2, 0, 1, 0, 2, 1, 0];
            let ranks = vec![vec![], vec![1, 2], vec![0]];
            let split = HostSplit {
                prediction: None,
                paired_columns: false,
                ranks,
                input: (0..3 * h)
                    .map(|i| ((i % 29) as f32 - 14.0) / 64.0)
                    .collect(),
                weights: (0..12).map(|i| (i + 1) as f32 / 16.0).collect(),
            };
            // Direct prefill chunks can start after row zero. Queued decode uses row-relative slots.
            let direct = split
                .compute_batch(
                    1,
                    &split.ranks[1..],
                    4,
                    &experts,
                    &ids,
                    h,
                    h,
                    top,
                    code,
                    (4.0, 25.0),
                )
                .unwrap();
            assert_eq!(direct.slots, [5, 6, 8]);
            let grouped = split
                .compute_slots(
                    vec![8, 6, 5],
                    None,
                    4,
                    &experts,
                    &ids,
                    h,
                    h,
                    top,
                    code,
                    (4.0, 25.0),
                )
                .unwrap();
            for (i, &slot) in grouped.slots.iter().enumerate() {
                let j = direct.slots.iter().position(|&s| s == slot).unwrap();
                assert!(
                    grouped.output[i * h..(i + 1) * h]
                        .iter()
                        .zip(&direct.output[j * h..(j + 1) * h])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            let joint = HostSplit {
                prediction: None,
                paired_columns: false,
                ranks: split.ranks[1..].to_vec(),
                input: split.input[h..].to_vec(),
                weights: split.weights[top..].to_vec(),
            };
            let worker = crate::inkling2_gpu::host_worker::HostWorker::default();
            let output = worker
                .run(
                    || joint.compute_early(&experts, &ids[top..], h, h, top, code, (4.0, 25.0), 4),
                    |rx| rx.recv().unwrap(),
                )
                .unwrap()
                .unwrap();
            assert_eq!(output.slots, [1, 2, 4]);
            assert!(output.output.iter().all(|v| v.is_finite()));
            assert!(output.output.iter().any(|v| *v != 0.0));
            assert_eq!(direct.output, output.output);
            let mut reference = Vec::new();
            for (row, ranks) in joint.ranks.iter().enumerate() {
                let mut scratch = vec![0.0; h * ranks.len()];
                joint
                    .compute_row(
                        row,
                        &experts,
                        &ids[top..],
                        h,
                        h,
                        top,
                        code,
                        (4.0, 25.0),
                        &mut Vec::new(),
                        &mut scratch,
                    )
                    .unwrap();
                reference.extend(scratch);
            }
            assert!(
                reference
                    .iter()
                    .zip(&output.output)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn rank_pairs_save_unique_cold_payloads_and_keep_retained_hits_on_device() {
        let a = [1, 2, 3, 4];
        let b = [1, 3, 5, 6];
        let sizes = |id| match id {
            1 => Some(12),
            2 | 5 => Some(7),
            3 => Some(9),
            4 => None,
            6 => Some(1),
            _ => unreachable!(),
        };
        assert_eq!(
            split_pair([&a, &b], |id| id == 3, 1, sizes),
            [vec![1], vec![2]]
        );
        assert_eq!(
            split_pair([&a, &b], |id| id == 3, 2, sizes),
            [vec![0, 1], vec![0, 2]]
        );
        assert_eq!(
            split_pair([&b, &a], |id| id == 3, 2, sizes),
            [vec![0, 2], vec![0, 1]]
        );
        assert!(
            split_pair([&a, &b], |_| true, 2, sizes)
                .iter()
                .all(Vec::is_empty)
        );
    }
    #[test]
    fn deterministic_source_ranks_exclude_permanent_device_weights_and_leave_a_gpu_rank() {
        let row = [8, 7, 6, 5];
        assert_eq!(
            split_row(&row, |id| id == 8, 2, 0, |id| Some(id as usize)),
            [1, 2]
        );
        assert_eq!(split_row(&row, |_| false, 8, 0, |_| Some(5)), [1, 2, 3]);
        assert_eq!(
            split_row(&row, |_| false, 2, 0, |id| (id == 5).then_some(1)),
            [3]
        );
        assert!(split_row(&row, |_| true, 2, 0, |_| Some(5)).is_empty());
    }

    #[test]
    fn current_cache_hits_release_cpu_ranks_even_when_their_frozen_priority_is_high() {
        use std::collections::HashSet;
        let ids = [1, 2, 3, 4];
        let scores = [0, 100, 80, 60, 40];
        let mut cache = HashSet::from([1, 3]);
        assert_eq!(
            split_row(
                &ids,
                |id| cache.contains(&id),
                2,
                0,
                |id| Some(scores[id as usize])
            ),
            [1, 3]
        );
        cache.insert(2);
        assert_eq!(
            split_row(
                &ids,
                |id| cache.contains(&id),
                2,
                0,
                |id| Some(scores[id as usize])
            ),
            [3]
        );
        cache.insert(4);
        assert!(
            split_row(
                &ids,
                |id| cache.contains(&id),
                2,
                0,
                |id| Some(scores[id as usize])
            )
            .is_empty()
        );
    }

    #[test]
    fn only_missing_experts_count_toward_the_gpu_floor() {
        let ids = [0, 1, 2, 3, 4, 5, 6, 7];
        for misses in 0..=8 {
            for floor in 0..=8 {
                for limit in 0..=8 {
                    let ranks =
                        split_row(&ids, |id| id as usize >= misses, limit, floor, |_| Some(1));
                    let count = limit.min(7).min(misses.saturating_sub(floor));
                    assert_eq!(ranks, (misses - count..misses).collect::<Vec<_>>());
                }
            }
        }
        // Unsupported host formats already require a GPU upload.
        assert_eq!(
            split_row(&ids, |id| id >= 4, 3, 2, |id| (id < 2).then_some(1)),
            [0, 1]
        );
    }
}
