//! Text-only EXL3 weight binding, with shape ownership from the canonical Inkling config.
//! These weights form a separate float-activation candidate from the source W4A4/W8A8 program.
use std::collections::BTreeMap;

use crate::config::{HfConfig, ModelConfig};
use crate::safetensors::exl3::{Exl3ExpertRuns, Exl3ExpertSpan, Exl3Projection};
use crate::safetensors::{StInfo, StModel};
use memra_quant::exl3::Codebook;

/// Read the source topology independently from the EXL3 numeric representation.
/// The export identifies its source quantizer and must describe the same text program.
pub fn source_geometry(
    candidate_json: &str,
    source_json: &str,
    groups_json: &str,
) -> Result<ModelConfig, String> {
    export_geometry(candidate_json, source_json, groups_json).map(|(cfg, _)| cfg)
}

struct ExportLayout {
    codebook: Codebook,
    expert_only: bool,
    bank_codebooks: Option<Vec<Codebook>>,
}

fn export_geometry(
    candidate_json: &str,
    source_json: &str,
    groups_json: &str,
) -> Result<(ModelConfig, ExportLayout), String> {
    let parse =
        |raw: &str| serde_json::from_str::<serde_json::Value>(raw).map_err(|e| e.to_string());
    let candidate = parse(candidate_json)?;
    let mut original = parse(source_json)?;
    let mut layout = if let Some(export) = candidate.get("inkling2_exl3") {
        if candidate.get("quantization_config").is_some()
            || export["experts"].as_str() != Some("exl3 mul1")
            || export["pad_tp3"].as_bool() != Some(false)
        {
            return Err("expected an unpadded MUL1 expert-only export".into());
        }
        // This representation carries its own attention floor. Preserve the declared floor
        // while checking every other text setting against the canonical architecture.
        let floor = candidate["text_config"]["log_scaling_n_floor"]
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|v| *v > 0)
            .ok_or("invalid MUL1 export attention floor")?;
        if !original["text_config"].is_object() {
            return Err("missing text config in the semantic source".into());
        }
        original["text_config"]["log_scaling_n_floor"] = floor.into();
        ExportLayout {
            codebook: Codebook::Mul1,
            expert_only: true,
            bank_codebooks: None,
        }
    } else {
        let quant = &candidate["quantization_config"];
        if quant["quant_method"].as_str() != Some("exl3")
            || quant["codebook"].as_str() != Some("mcg")
        {
            return Err("expected an EXL3 MCG export".into());
        }
        let expert_only = quant.get("original_quantization_config").is_none()
            && quant["expert_bpw"]
                .as_f64()
                .is_some_and(|v| (1.0..=8.0).contains(&v))
            && quant["head_bits"].as_u64() == Some(16)
            && quant["out_scales"].as_str() == Some("always");
        if !expert_only
            && quant.get("original_quantization_config") != original.get("quantization_config")
        {
            return Err("EXL3 export names a different source quantization program".into());
        }
        ExportLayout {
            codebook: Codebook::Mcg,
            expert_only,
            bank_codebooks: None,
        }
    };
    for key in [
        "model_type",
        "architectures",
        "text_config",
        "eos_token_id",
        "vision_config",
        "mtp_config",
    ] {
        if candidate.get(key) != original.get(key) {
            return Err(format!(
                "EXL3 export differs from the semantic source in {key}"
            ));
        }
    }
    let mut cfg = ModelConfig::from_hf(&HfConfig::try_parse(&original.to_string())?);
    cfg.attach_quant_groups(groups_json)?;
    if let Some(declaration) = candidate.get("memra_expert_bank_codebooks") {
        let values = declaration
            .as_array()
            .ok_or("expected expert bank codebook array")?;
        let layers = cfg
            .inkling2
            .as_ref()
            .ok_or("missing Inkling geometry")?
            .num_hidden_layers;
        if values.len() != layers as usize {
            return Err(format!(
                "expected {layers} expert bank codebooks, got {}",
                values.len()
            ));
        }
        layout.bank_codebooks = Some(
            values
                .iter()
                .map(|v| match v.as_str() {
                    Some("mul1") => Ok(Codebook::Mul1),
                    Some("mcg") => Ok(Codebook::Mcg),
                    _ => Err(format!("unsupported expert bank codebook {v}")),
                })
                .collect::<Result<_, _>>()?,
        );
    }
    Ok((cfg, layout))
}

pub struct Exl3Expert<'a> {
    pub gate: Exl3Projection<'a>,
    pub up: Exl3Projection<'a>,
    pub down: Exl3Projection<'a>,
    pub upload_span: Option<Exl3ExpertSpan<'a>>,
    pub upload_runs: Option<Exl3ExpertRuns<'a>>,
}

/// Host byte ranges of one expert and its three projections' descriptor offsets.
pub type Exl3UploadParts<'s> = (&'s [&'s [u8]], [[usize; 3]; 3]);

impl Exl3Expert<'_> {
    /// Host ranges and descriptor offsets consumed by the direct and batched GPU upload paths.
    pub fn upload_parts(
        &self,
        contiguous: bool,
        segmented: bool,
        exact_bytes: Option<usize>,
    ) -> Option<Exl3UploadParts<'_>> {
        if let Some(span) = self
            .upload_span
            .as_ref()
            .filter(|span| contiguous && exact_bytes.is_none_or(|size| size == span.bytes.len()))
        {
            return Some((std::slice::from_ref(&span.bytes), span.offsets));
        }
        self.upload_runs
            .as_ref()
            .filter(|_| segmented)
            .map(|runs| (runs.ranges.as_ref(), runs.offsets))
    }
}

pub struct Exl3TextWeights<'a> {
    /// Default codebook declared by the base export.
    pub codebook: Codebook,
    /// Physical codebook verified on all three projections of every expert in each layer.
    pub bank_codebooks: Vec<Codebook>,
    /// The source topology with float expert activations used by this EXL3 candidate.
    pub text_plan: crate::model_plan::ModelPlan,
    /// Uncompressed tensors keyed by their canonical checkpoint name.
    pub plain: BTreeMap<String, (&'a StInfo, &'a [u8])>,
    /// Compressed trunk projections keyed by their canonical checkpoint name, including `.weight`.
    pub projections: BTreeMap<String, Exl3Projection<'a>>,
    /// Physical layer then expert id. Each projection can have its own integer rate.
    pub experts: Vec<Vec<Exl3Expert<'a>>>,
}

impl<'a> Exl3TextWeights<'a> {
    pub fn expert_codebook_label(&self) -> &'static str {
        match self.bank_codebooks.first() {
            Some(first) if self.bank_codebooks.iter().all(|v| v == first) => first.marker().0,
            Some(_) => "mixed",
            None => self.codebook.marker().0,
        }
    }

    /// Verify the declared export layout and bind its physical tensors to the semantic source.
    pub fn from_export(
        model: &'a StModel,
        candidate_json: &str,
        source_json: &str,
        groups_json: &str,
    ) -> Result<(ModelConfig, Self), String> {
        let (config, layout) = export_geometry(candidate_json, source_json, groups_json)?;
        let weights = Self::bind_layout(model, &config, layout)?;
        Ok((config, weights))
    }

    /// Bind the main text index. Separate vision and draft files stay outside this text route.
    pub fn bind(model: &'a StModel, config: &ModelConfig) -> Result<Self, String> {
        Self::bind_layout(
            model,
            config,
            ExportLayout {
                codebook: Codebook::Mcg,
                expert_only: false,
                bank_codebooks: None,
            },
        )
    }

    fn bind_layout(
        model: &'a StModel,
        config: &ModelConfig,
        layout: ExportLayout,
    ) -> Result<Self, String> {
        let ExportLayout {
            codebook,
            expert_only,
            bank_codebooks,
        } = layout;
        let ink = config
            .inkling2
            .as_ref()
            .ok_or("EXL3 text binding needs an Inkling config")?;
        if ink.loop_config.is_some() {
            return Err("this EXL3 binding expects the straight text program".into());
        }
        let mut plain = BTreeMap::new();
        let mut projections = BTreeMap::new();
        let mut visual_planes = 0;
        for (name, spec) in super::expected_census(config)? {
            if expert_only && name.starts_with("model.visual.") {
                let info = model
                    .info(&name)
                    .ok_or_else(|| format!("missing source tensor {name}"))?;
                if info.dtype != spec.dtype || info.shape != spec.shape {
                    return Err(format!(
                        "{name}: visual tensor differs from the source layout"
                    ));
                }
                visual_planes += 1;
                continue;
            }
            if !name.starts_with("model.llm.") || name.contains(".mlp.experts.") {
                continue;
            }
            if let Some((info, bytes)) = model.raw(&name) {
                // The quantizer may cast a dense source float tensor to binary16 on export.
                let float_cast =
                    !expert_only && info.dtype == "F16" && matches!(spec.dtype, "BF16" | "F32");
                if info.shape != spec.shape || (info.dtype != spec.dtype && !float_cast) {
                    return Err(format!(
                        "{name}: EXL3 plain tensor {} {:?} differs from the expected {} {:?}",
                        info.dtype, info.shape, spec.dtype, spec.shape
                    ));
                }
                plain.insert(name, (info, bytes));
                continue;
            }
            if expert_only {
                return Err(format!(
                    "expert-only EXL3 export is missing source tensor {name}"
                ));
            }
            let prefix = name
                .strip_suffix(".weight")
                .ok_or_else(|| format!("missing text tensor {name}"))?;
            let [outputs, inputs] = spec.shape.as_slice() else {
                return Err(format!("missing dense text tensor {name}"));
            };
            let projection = model.exl3_mcg(prefix, *inputs as usize, *outputs as usize)?;
            projections.insert(name, projection);
        }
        let mut experts = Vec::with_capacity(ink.num_hidden_layers as usize);
        let hidden = ink.hidden_size as usize;
        let width = ink.intermediate_size as usize;
        let bank_codebooks =
            bank_codebooks.unwrap_or_else(|| vec![codebook; ink.num_hidden_layers as usize]);
        for (layer, &codebook) in bank_codebooks.iter().enumerate() {
            let [gate_name, up_name, down_name] = match codebook {
                Codebook::Mcg => ["gate_proj", "up_proj", "down_proj"],
                Codebook::Mul1 => ["w1", "w3", "w2"],
            };
            let mut weights = Vec::with_capacity(ink.n_routed_experts as usize);
            for id in 0..ink.n_routed_experts {
                let prefix = format!("model.llm.layers.{layer}.mlp.experts.{id}");
                let gate = model.exl3_projection(
                    &format!("{prefix}.{gate_name}"),
                    hidden,
                    width,
                    codebook,
                )?;
                let up = model.exl3_projection(
                    &format!("{prefix}.{up_name}"),
                    hidden,
                    width,
                    codebook,
                )?;
                let down = model.exl3_projection(
                    &format!("{prefix}.{down_name}"),
                    width,
                    hidden,
                    codebook,
                )?;
                let anchor = format!("{prefix}.{gate_name}.trellis");
                let upload_span = model.exl3_expert_span(&anchor, [&gate, &up, &down]);
                let upload_runs = model.exl3_expert_runs(&anchor, [&gate, &up, &down]);
                weights.push(Exl3Expert {
                    gate,
                    up,
                    down,
                    upload_span,
                    upload_runs,
                });
            }
            experts.push(weights);
        }
        let groups = projections.len() + experts.iter().map(|e| 3 * e.len()).sum::<usize>();
        // Each preceding lookup bound a unique required name. Counting now detects any extras.
        let expected = plain.len() + visual_planes + 4 * groups;
        let found = model.names().count();
        if expected != found {
            return Err(format!(
                "EXL3 text expects {expected} planes, found {found}"
            ));
        }
        let modes =
            vec![crate::model_plan::ExpertActivationMode::Float; ink.num_hidden_layers as usize];
        let text_plan = super::plan_with_expert_activation(config, &modes)
            .map_err(|e| format!("EXL3 source topology: {e:?}"))?;
        Ok(Self {
            codebook,
            bank_codebooks,
            text_plan,
            plain,
            projections,
            experts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn mul1_export_preserves_its_floor_and_rejects_different_topology_or_packing() {
        let source = include_str!("fixtures/small-config.json");
        let groups = include_str!("fixtures/small-hf-quant-config.json");
        let mut config: serde_json::Value = serde_json::from_str(source).unwrap();
        config
            .as_object_mut()
            .unwrap()
            .remove("quantization_config");
        config["inkling2_exl3"] = json!({"experts":"exl3 mul1", "pad_tp3":false});
        for floor in [8192, 128000] {
            config["text_config"]["log_scaling_n_floor"] = json!(floor);
            let (cfg, layout) = export_geometry(&config.to_string(), source, groups).unwrap();
            assert_eq!(cfg.inkling2.unwrap().log_scaling_n_floor, floor);
            assert_eq!(layout.codebook, Codebook::Mul1);
            assert!(layout.expert_only);
        }
        let mut mixed = config.clone();
        let layers = mixed["text_config"]["num_hidden_layers"].as_u64().unwrap() as usize;
        let mut banks = vec!["mul1"; layers];
        banks[1] = "mcg";
        mixed["memra_expert_bank_codebooks"] = json!(banks);
        let (_, layout) = export_geometry(&mixed.to_string(), source, groups).unwrap();
        let declared = layout.bank_codebooks.unwrap();
        assert_eq!(declared[0], Codebook::Mul1);
        assert_eq!(declared[1], Codebook::Mcg);
        for invalid in [json!(["mcg"]), json!(vec!["unknown"; layers]), json!(null)] {
            mixed["memra_expert_bank_codebooks"] = invalid;
            assert!(export_geometry(&mixed.to_string(), source, groups).is_err());
        }
        for (pointer, value) in [
            ("/inkling2_exl3/pad_tp3", json!(true)),
            ("/text_config/log_scaling_n_floor", json!(0)),
            ("/text_config/hidden_size", json!(8)),
        ] {
            let mut bad = config.clone();
            *bad.pointer_mut(pointer).unwrap() = value;
            assert!(
                export_geometry(&bad.to_string(), source, groups).is_err(),
                "{pointer}"
            );
        }
    }
}
