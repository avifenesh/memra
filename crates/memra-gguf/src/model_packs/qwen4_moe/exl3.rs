//! Physical EXL3 planes of the Qwen4 program. Keep logical dimensions and load
//! transforms from the family schema; the archive pads linear maps to 128.
use crate::source::TensorCensus;
use crate::tensor_contract::*;
use std::collections::BTreeMap;

pub fn buffer_name(name: &str) -> String {
    name.replace(
        ".ple_embedding.ngram_heads_",
        ".ple_embedding.ngram_embedding.head_",
    )
    .replace(
        ".ple_embedding.layer_multipliers",
        ".ple_embedding.ngram_embedding.layer_multipliers",
    )
}

fn auxiliary(
    base: &TensorRequirement,
    name: String,
    shape: Vec<u64>,
    quant: QuantConstraint,
) -> TensorRequirement {
    TensorRequirement {
        id: TensorId::Family {
            family: "qwen4_exl3",
            key: name.clone(),
        },
        names: vec![name],
        shape,
        quant,
        transform: TensorTransform::Identity,
        auxiliaries: None,
        match_mode: TensorMatch::OneOf,
        owner: base.owner,
        required: true,
    }
}

#[allow(clippy::result_large_err)]
fn linear(
    rows: &mut Vec<TensorRequirement>,
    mut r: TensorRequirement,
    widths: &BTreeMap<&str, u64>,
) -> Result<(), TensorContractError> {
    let stem = r.names[0].trim_end_matches(".weight").to_owned();
    let key = format!("{stem}.trellis");
    let words = *widths
        .get(key.as_str())
        .ok_or_else(|| TensorContractError::Missing {
            id: r.id.clone(),
            accepted_names: vec![key.clone()],
        })?;
    if !matches!(words, 48 | 56 | 64 | 72 | 80 | 88 | 96 | 104 | 112 | 128) {
        return Err(TensorContractError::UnsupportedPlanOperation {
            operation: "unsupported EXL3 tile width",
        });
    }
    let n = r.shape[0].next_multiple_of(128);
    let k = r.shape[1].next_multiple_of(128);
    for (suffix, shape, quant) in [
        ("suh", vec![k], QuantConstraint::ExactFloat(FloatType::F16)),
        ("svh", vec![n], QuantConstraint::ExactFloat(FloatType::F16)),
        ("mul1", vec![], QuantConstraint::I32),
    ] {
        rows.push(auxiliary(&r, format!("{stem}.{suffix}"), shape, quant));
    }
    r.names = vec![key];
    r.shape = vec![k / 16, n / 16, words];
    r.quant = QuantConstraint::I16;
    r.auxiliaries = None;
    rows.push(r);
    Ok(())
}

#[allow(clippy::result_large_err)]
pub fn physical_contract(
    logical: TensorContract,
    census: &TensorCensus,
) -> Result<TensorContract, TensorContractError> {
    let widths: BTreeMap<_, _> = census
        .tensors
        .iter()
        .filter_map(|t| {
            let [_, _, words] = t.entry.shape.as_slice() else {
                return None;
            };
            Some((t.physical_name.as_str(), *words))
        })
        .collect();
    let mut rows = Vec::new();
    let half = QuantConstraint::ExactFloat(FloatType::F16);
    for mut r in logical.requirements {
        let name = r.names[0].clone();
        if name.ends_with(".ngram_embedding.weight_scale") {
            continue;
        }
        if r.match_mode == TensorMatch::All {
            let dim = r.shape[1];
            for key in &mut r.names {
                *key = key.replace(".weight", ".trellis");
            }
            r.shape[1] = 1 + dim / 2;
            r.quant = QuantConstraint::I16;
            let stem = name.split_once(".shard_").unwrap().0;
            let heads = logical_heads(census, stem)?;
            rows.push(auxiliary(
                &r,
                format!("{stem}.head_bias"),
                vec![heads, dim],
                half,
            ));
        } else if r.id == TensorId::TokenEmbedding {
            let groups = r.shape[1].div_ceil(256);
            let stem = name.trim_end_matches(".weight");
            rows.push(auxiliary(
                &r,
                format!("{stem}.signs"),
                vec![groups, 256],
                half,
            ));
            r.names = vec![format!("{stem}.trellis")];
            r.shape[1] = groups * 97; // one scale + 256 six-bit symbols
            r.quant = QuantConstraint::I16;
        } else if r.quant == QuantConstraint::I64 {
            r.names[0] = buffer_name(&name);
        } else if name.ends_with(".attn.qkv.weight") && name.starts_with("model.visual.") {
            // The original ViT QKV and three split EXL3 matrices coexist.
            let h = r.shape[1];
            for proj in ["q_proj", "k_proj", "v_proj"] {
                let stem = name.replace("qkv.weight", proj);
                let p = auxiliary(&r, format!("{stem}.weight"), vec![h, h], half);
                linear(&mut rows, p, &widths)?;
                rows.push(auxiliary(&r, format!("{stem}.bias"), vec![h], half));
            }
        } else if matches!(r.id, TensorId::Expert { .. } | TensorId::OutputProjection)
            || name.ends_with(".weight")
                && [
                    ".shared_expert.",
                    ".self_attn.",
                    ".linear_attn.in_proj_qkv.",
                    ".linear_attn.in_proj_z.",
                    ".linear_attn.out_proj.",
                    "mtp.fc_",
                    ".attn.proj.",
                    ".linear_fc1.",
                    ".linear_fc2.",
                ]
                .iter()
                .any(|s| name.contains(s))
                && r.shape.len() == 2
        {
            linear(&mut rows, r, &widths)?;
            continue;
        } else if !(name.ends_with(".attn.qkv.bias")
            || name == "model.visual.pos_embed.weight"
            || name.contains(".linear_attn.norm.")
            || name.contains(".linear_attn.conv1d.")
            || name.ends_with(".A_log")
            || name.ends_with(".dt_bias")
            || name.contains(".self_attn.")
            || name.contains(".ple.norm_")
            || name == "mtp.pre_fc_norm_embedding.weight")
        {
            if name.ends_with(".mlp.linear_fc1.bias") {
                r.shape[0] = r.shape[0].next_multiple_of(128);
            }
            r.quant = half;
        }
        rows.push(r);
    }
    Ok(TensorContract {
        dialect: logical.dialect,
        requirements: rows,
    })
}

#[allow(clippy::result_large_err)]
fn logical_heads(census: &TensorCensus, stem: &str) -> Result<u64, TensorContractError> {
    let offsets = format!("{stem}.head_offsets");
    census
        .tensors
        .iter()
        .find(|t| t.physical_name == offsets)
        .and_then(|t| t.entry.shape.first())
        .copied()
        .ok_or(TensorContractError::UnsupportedPlanOperation {
            operation: "missing n-gram offsets",
        })
}
