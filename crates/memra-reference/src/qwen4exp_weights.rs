//! Checkpoint -> [`ReferenceWeights`] for the `qwen4_exp` program (the `qwen4_exp` and
//! `qwen4_moe` packs): contract load transforms, the zero-centered norm fold, the fused
//! gate/up bank split and the sharded n-gram table. Shared by the tiny parity gate and the
//! checkpoint parity runner, so both bind a checkpoint through one loader.

use crate::{ReferenceTensor, ReferenceWeights};
use memra_gguf::config::ModelConfig;
use memra_gguf::safetensors::StModel;
use memra_gguf::tensor_contract::{
    LayerTensor, TensorId, TensorMatch, TensorOwner, TensorRequirement, TensorTransform,
};

/// Effective-weight fold: every Qwen4ExpTextRMSNorm / Qwen3_5RMSNorm /
/// GemmaRMSNorm row ships zero-centered and computes `(1+w) * x̂`
/// (modular_qwen4_exp.py L859-861 zero-init receipt; Qwen3_5RMSNorm.forward;
/// SGLang GemmaRMSNorm for the MTP glue). The reference consumes EFFECTIVE
/// weights, so +1 folds here at binding. The ONE carve-out is the GDN gated
/// output norm `linear_attn.norm.weight` (Qwen4ExpTextRMSNormGated: plain
/// `w * x̂`, ones-init: same carve-out as llama.cpp qwen.py:302-303).
pub fn norm_needs_plus_one(name: &str) -> bool {
    const FOLDED_SUFFIXES: &[&str] = &[
        ".hc_norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".q_layernorm.weight",
        ".k_layernorm.weight",
        ".norm_key.weight",
        ".norm_query.weight",
        ".norm_conv.weight",
    ];
    if name == "mtp.pre_fc_norm_embedding.weight" || name == "mtp.pre_fc_norm_hidden.weight" {
        return true;
    }
    FOLDED_SUFFIXES.iter().any(|suffix| name.ends_with(suffix))
}

pub fn load_reference_weights<'a>(
    st: &StModel,
    cfg: &ModelConfig,
    requirements: impl IntoIterator<Item = &'a TensorRequirement>,
) -> ReferenceWeights {
    let ssm = cfg.ssm.as_ref().expect("qwen4_exp carries an ssm block");
    let nk = ssm.group_count as usize;
    let nv = ssm.time_step_rank as usize;
    let hk = ssm.state_size as usize;
    let hv = (ssm.inner_size / ssm.time_step_rank) as usize;

    let mut weights = ReferenceWeights::new();
    for requirement in requirements {
        if matches!(requirement.owner, TensorOwner::Vision(_)) {
            continue; // text-only execution: the tower is censused, not run
        }
        match requirement.match_mode {
            TensorMatch::All => {
                // The ngram shard bank: ONE semantic table, concat on dim 0 in
                // shard order (the pack sorted the names by shard index).
                let mut data = Vec::new();
                let mut rows = 0usize;
                let mut width = 0usize;
                for name in &requirement.names {
                    let (info, bytes) = st
                        .raw(name)
                        .unwrap_or_else(|| panic!("bound tensor {name} vanished"));
                    assert_eq!(info.dtype, "BF16", "{name} dtype");
                    rows += info.shape[0] as usize;
                    width = info.shape[1] as usize;
                    data.extend(bf16_to_f32(bytes));
                }
                weights.insert(
                    requirement.id.clone(),
                    ReferenceTensor::new(vec![rows, width], data).expect("ngram bank shape"),
                );
            }
            TensorMatch::OneOf => {
                let name = &requirement.names[0];
                let (info, bytes) = st
                    .raw(name)
                    .unwrap_or_else(|| panic!("bound tensor {name} vanished"));
                let shape: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
                if info.dtype == "I64" {
                    let ints: Vec<i64> = bytes
                        .chunks_exact(8)
                        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    weights.insert(
                        requirement.id.clone(),
                        ReferenceTensor::new_i64(shape, ints).expect("i64 tensor shape"),
                    );
                    continue;
                }
                assert_eq!(info.dtype, "BF16", "{name} dtype");
                let mut shape = shape;
                // shared_expert_gate ships [1, hidden]; the reference consumes
                // the squeezed [hidden] row (deterministic_fixture layout).
                if matches!(
                    requirement.id,
                    TensorId::Layer {
                        tensor: LayerTensor::SharedMlpInputGate,
                        ..
                    }
                ) && shape.first() == Some(&1)
                {
                    shape.remove(0);
                }
                // The PLE depthwise conv ships [wide, 1, kernel]; the reference
                // consumes the squeezed [wide, kernel] form (contract transform
                // stays Identity for family rows: the squeeze is binding work,
                // like the GDN conv row's Conv1dSqueezeReorder without reorder).
                if name.ends_with("ple.conv1d.weight") && shape.len() == 3 && shape[1] == 1 {
                    shape.remove(1);
                }
                let mut data = bf16_to_f32(bytes);
                if norm_needs_plus_one(name) {
                    for value in &mut data {
                        *value += 1.0;
                    }
                }
                let (shape, data) =
                    apply_transform(requirement.transform, name, shape, data, nk, nv, hk, hv);
                if requirement.transform == TensorTransform::SplitExpertGateUp {
                    // [experts, 2*ff, hidden], gate rows first per expert
                    // (Qwen3NextExperts: linear(x, gate_up[e]).chunk(2)).
                    let TensorId::Layer { index, .. } = requirement.id else {
                        panic!("SplitExpertGateUp outside a layer tensor: {name}");
                    };
                    let (experts, two_ff, hidden) = (shape[0], shape[1], shape[2]);
                    let ff = two_ff / 2;
                    let mut gate = Vec::with_capacity(experts * ff * hidden);
                    let mut up = Vec::with_capacity(experts * ff * hidden);
                    for expert in 0..experts {
                        let base = expert * two_ff * hidden;
                        gate.extend_from_slice(&data[base..base + ff * hidden]);
                        up.extend_from_slice(&data[base + ff * hidden..base + two_ff * hidden]);
                    }
                    let bank_shape = vec![experts, ff, hidden];
                    weights.insert(
                        TensorId::Layer {
                            index,
                            tensor: LayerTensor::MoeExpertGateBank,
                        },
                        ReferenceTensor::new(bank_shape.clone(), gate).expect("gate bank"),
                    );
                    weights.insert(
                        TensorId::Layer {
                            index,
                            tensor: LayerTensor::MoeExpertUpBank,
                        },
                        ReferenceTensor::new(bank_shape, up).expect("up bank"),
                    );
                    continue;
                }
                weights.insert(
                    requirement.id.clone(),
                    ReferenceTensor::new(shape, data)
                        .unwrap_or_else(|e| panic!("{name} shape: {e}")),
                );
            }
        }
    }
    weights
}

/// The qwen4_exp per-layer load transforms, applied to the HF row-major f32
/// buffer. GDN reorders mirror hf_mapping.rs / llama.cpp conversion/qwen.py
/// (dst V-head `j*nk + g` <- src `g*(nv/nk) + j`), which is what makes the
/// reference's `key_head = value_head % key_heads` mapping equal HF's
/// `repeat_interleave` grouping.
#[allow(clippy::too_many_arguments)]
fn apply_transform(
    transform: TensorTransform,
    name: &str,
    shape: Vec<usize>,
    mut data: Vec<f32>,
    nk: usize,
    nv: usize,
    hk: usize,
    hv: usize,
) -> (Vec<usize>, Vec<f32>) {
    match transform {
        TensorTransform::Identity | TensorTransform::SplitExpertGateUp => (shape, data),
        TensorTransform::NormAddOne => {
            for value in &mut data {
                *value += 1.0;
            }
            (shape, data)
        }
        TensorTransform::NegExpReorderHeads => {
            for value in &mut data {
                *value = -value.exp();
            }
            (
                shape.clone(),
                reorder_rows_v(&data, nv, nk, 1, 1, 0, shape[0]),
            )
        }
        TensorTransform::ReorderHeads => (
            shape.clone(),
            reorder_rows_v(&data, nv, nk, 1, 1, 0, shape[0]),
        ),
        TensorTransform::AbReorderRows => {
            let width = shape[1];
            (
                shape.clone(),
                reorder_rows_v(&data, nv, nk, 1, width, 0, nv),
            )
        }
        TensorTransform::ZReorderRows => {
            let width = shape[1];
            let rows = shape[0];
            (
                shape.clone(),
                reorder_rows_v(&data, nv, nk, hv, width, 0, rows),
            )
        }
        TensorTransform::QkvVReorderRows => {
            let width = shape[1];
            let rows = shape[0];
            (
                shape.clone(),
                reorder_rows_v(&data, nv, nk, hv, width, 2 * nk * hk, rows),
            )
        }
        TensorTransform::Conv1dSqueezeReorder => {
            // [C, 1, K] row-major == [C][K]; squeeze, reorder the V channel band.
            assert_eq!(shape.len(), 3, "{name} conv shape");
            let channels = shape[0];
            let kernel = shape[2];
            let squeezed = vec![channels, kernel];
            (
                squeezed,
                reorder_rows_v(&data, nv, nk, hv, kernel, 2 * nk * hk, channels),
            )
        }
        TensorTransform::OutReorderColumns => {
            let rows = shape[0];
            let width = shape[1];
            (
                shape.clone(),
                reorder_cols_v(&data, rows, width, nv, nk, hv),
            )
        }
        other => panic!("unexpected transform {other:?} on {name} for qwen4_exp"),
    }
}

fn reorder_rows_v(
    data: &[f32],
    nv: usize,
    nk: usize,
    head_dim: usize,
    row_width: usize,
    row_lo: usize,
    row_hi: usize,
) -> Vec<f32> {
    assert_eq!(row_hi - row_lo, nv * head_dim, "V band width");
    let per_key = nv / nk;
    let mut out = data.to_vec();
    for j in 0..per_key {
        for g in 0..nk {
            let dst_head = j * nk + g;
            let src_head = g * per_key + j;
            for d in 0..head_dim {
                let dst = (row_lo + dst_head * head_dim + d) * row_width;
                let src = (row_lo + src_head * head_dim + d) * row_width;
                out[dst..dst + row_width].copy_from_slice(&data[src..src + row_width]);
            }
        }
    }
    out
}

fn reorder_cols_v(
    data: &[f32],
    rows: usize,
    width: usize,
    nv: usize,
    nk: usize,
    head_dim: usize,
) -> Vec<f32> {
    assert_eq!(width, nv * head_dim, "column band width");
    let per_key = nv / nk;
    let mut out = data.to_vec();
    for row in 0..rows {
        let base = row * width;
        for j in 0..per_key {
            for g in 0..nk {
                let dst_head = j * nk + g;
                let src_head = g * per_key + j;
                for d in 0..head_dim {
                    out[base + dst_head * head_dim + d] = data[base + src_head * head_dim + d];
                }
            }
        }
    }
    out
}

fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect()
}
