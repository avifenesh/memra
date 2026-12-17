//! Qwen4-35B-A3B (`qwen4_moe`) pack — census-gated safetensors ingest
//! (research/qwen4moe-5090-20261212).
//!
//! transformers 5.27 defines every `qwen4_moe` module as a subclass of `qwen4_exp`
//! (raw/modular_qwen4_moe.py overrides config defaults, the vision `out_hidden_size` and the
//! load-time `mtp.*` skip only), so this pack runs the `qwen4_exp` program on its own
//! config and owns only the artifact contract. The geometry still comes from this
//! checkpoint's config, never from the Flash-Next sibling.
//!
//! Artifact: `Avifenesh/Qwen4-35B-A3B-NVFP4` (95,849 tensors, 42.56 GiB; census
//! raw/census-names.tsv). Against the Flash-Next NVFP4 mint it differs in three places, all
//! carried by [`ARTIFACT_LAYOUT`]:
//!   * W4A16 export: per-expert modelopt rows have NO `input_scale` sibling;
//!   * the MTP block's experts are per-expert NVFP4 too (the mint grafts fused BF16);
//!   * the n-gram table is 128 F8_E4M3 shards plus ONE F32 `ngram_embedding.weight_scale` [1].

use super::qwen4_exp::{self, ArtifactLayout, ExpertDialect, NgramLayout};
use super::*;
use crate::config::HfConfig;

pub mod exl3;

/// The `Avifenesh/Qwen4-35B-A3B-NVFP4` layout (census 2026-12-12).
pub const ARTIFACT_LAYOUT: ArtifactLayout = ArtifactLayout {
    experts: ExpertDialect::PerExpertModelopt,
    mtp_experts: ExpertDialect::PerExpertModelopt,
    input_scale: false,
    ngram: NgramLayout::ShardedFp8E4m3TensorScale,
};

/// The official BF16 source (`Qwen/Qwen4-35B-A3B`): fused 3D routed-expert banks in the trunk
/// and the MTP block, and the n-gram table as sharded BF16. This is the checkpoint the
/// Transformers oracle loads, so checkpoint parity binds it.
pub const SOURCE_LAYOUT: ArtifactLayout =
    ArtifactLayout::for_expert_dialect(ExpertDialect::FusedBanks);

/// Name of the first trunk layer's fused gate/up bank, present only in the BF16 source layout.
pub const SOURCE_PROBE_TENSOR: &str = "model.layers.0.mlp.experts.gate_up_proj";

/// The tensor contract for the BF16 source layout.
#[allow(clippy::result_large_err)]
pub fn source_contract(
    config: &ModelConfig,
    plan: &ModelPlan,
    dialect: CheckpointDialect,
) -> Result<TensorContract, TensorContractError> {
    qwen4_exp::tensor_contract_for_layout(config, plan, dialect, SOURCE_LAYOUT)
}

pub static PACK: ModelPack = ModelPack {
    family: "qwen4_moe",
    output_head: OutputHeadContract::SeparateHead,
    tensor_consumption: TensorConsumption::Report,
    auxiliary_files: &[],
    aliases: &["qwen4_moe", "qwen4moe", "qwen4_moe_text"],
    config_layout: ConfigLayout::FlatOrTextConfig,
    tokenizer_sources: &[TokenizerSource::TokenizerJson],
    template: TemplateContract::ArtifactRequired,
    // CPU fixture only. No checkpoint, rewrite or serving qualification.
    support: Some(NativeSupport::NativeReference),
    gates: &[
        Gate::Config,
        Gate::TokenizerTemplate,
        Gate::TensorCensus,
        Gate::TinyParity,
        Gate::CheckpointParity,
        Gate::RewriteParity,
        Gate::Serve,
    ],
    // F32 reference vs Transformers 5.27: max logit delta 1.50e-7 on the
    // fixture. No wider reduced-precision checkpoint class is registered.
    checkpoint_parity: Some(CheckpointParityGate {
        max_abs: 1e-5,
        max_rel: 1e-5,
        require_argmax: true,
    }),
    // The official BF16 checkpoint (Qwen/Qwen4-35B-A3B@c93e56b) on the default 1,2,3,4 probe:
    // Transformers 5.27.1 runs its own F32 program on the GB10 CPU and on its GPU (PyTorch
    // reference GDN and conv kernels, TF32 off) and the two differ by up to 2.54e-5 across all
    // 248,320 logits, with the same argmax and top 10. As for deepseek_v41, a native backend may
    // sit twice that far from the source and must give the same argmax
    // (research/modelplan-onboarding-qwen4-exl3-20261215/checkpoint-bf16/). The tiny gate keeps
    // the 1e-5 band above.
    checkpoint_parity_classes: &[ClassParityGate {
        numeric_class: "source-weights-float32-accumulation",
        gate: CheckpointParityGate {
            max_abs: 5.1e-5,
            max_rel: 0.0,
            require_argmax: true,
        },
        tape: None,
    }],
    checkpoint_probe: None,
    checkpoint_requests: &[],
    matches_config: |config| matches!(config.arch, Arch::Qwen4Moe) && config.qwen4exp.is_some(),
    plan_builder: canonical_plan,
    tensor_schema,
    tiny_plan: Some(tiny_plan),
};

// result_large_err: TensorContractError's size is the pack contract's business (the qwen4_exp
// pack allows it module-wide for the same signature).
#[allow(clippy::result_large_err)]
fn tensor_schema(
    config: &ModelConfig,
    plan: &ModelPlan,
    dialect: CheckpointDialect,
    _options: ContractOptions,
) -> Result<TensorContract, TensorContractError> {
    qwen4_exp::tensor_contract_for_layout(config, plan, dialect, ARTIFACT_LAYOUT)
}

/// Four-layer text miniature. The CLI pins the main and MTP logit streams
/// against the family-specific oracle in modelplan-onboarding-qwen4-exl3-20261215.
fn tiny_plan() -> Result<ModelPlan, PlanCompileError> {
    canonical_plan(&ModelConfig::from_hf(&HfConfig::parse(
        r#"{"model_type":"qwen4_moe","text_config":{
        "model_type":"qwen4_moe_text","eos_token_id":63,
        "num_hidden_layers":4,"hidden_size":16,
        "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
        "intermediate_size":32,"vocab_size":64,"max_position_embeddings":64,
        "rms_norm_eps":0.000001,"full_attention_interval":4,
        "rope_parameters":{"rope_theta":10000,"partial_rotary_factor":0.25,
        "mrope_section":[1,1,2],"mrope_interleaved":true},
        "linear_conv_kernel_dim":4,"linear_key_head_dim":4,"linear_value_head_dim":4,
        "linear_num_key_heads":1,"linear_num_value_heads":2,
        "num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":8,
        "shared_expert_intermediate_size":8,
        "indexer_n_heads":1,"indexer_kv_heads":1,"indexer_head_dim":4,
        "indexer_compress_ratio":4,"indexer_budget":8,
        "hc_count":2,"hc_lowrank":4,
        "ngram_size":3,"heads_per_ngram":2,"ngram_vocab_size_base":64,
        "make_ngram_vocab_size_divisible_by":128,"split_ngram_parts":2,
        "ple_layer_ids":[2],"ple_embed_dim":16,"ple_conv_kernel_size":4,
        "output_gate_type":"sigmoid",
        "mtp":{"num_hidden_layers":1,"rope_theta":10000},"mtp_num_hidden_layers":1}}"#,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Arch;
    use crate::tensor_contract::{
        ExpertTensor, FloatType, IntegerType, QuantConstraint, QuantLayout, StorageLayout,
        TensorCensusEntry, TensorId,
    };
    use std::collections::BTreeMap;

    const RAW: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../research/qwen4moe-5090-20261212/raw"
    );

    fn artifact_config() -> ModelConfig {
        let text = std::fs::read_to_string(format!("{RAW}/config.json"))
            .expect("the tracked qwen4_moe config fixture is required");
        ModelConfig::from_hf(&HfConfig::parse(&text))
    }

    #[test]
    fn tiny_plan_compiles_for_the_qwen4_moe_model_type() {
        let plan = PACK.compile_tiny_plan().unwrap();
        assert_eq!(plan.layers.len(), 4);
        assert_eq!(plan.mtp_blocks.len(), 1);
    }

    #[test]
    fn artifact_config_parses_to_its_own_arch_and_geometry() {
        let config = artifact_config();
        assert_eq!(config.arch, Arch::Qwen4Moe);
        assert_eq!(config.n_embd, 2048);
        assert_eq!(config.n_layer - config.nextn_predict_layers, 40);
        assert_eq!(config.nextn_predict_layers, 1);
        assert_eq!(config.n_head, 16);
        assert_eq!(config.n_head_kv, 2);
        let moe = config.moe.as_ref().unwrap();
        assert_eq!(moe.expert_count, 256);
        assert_eq!(moe.expert_used_count, 8);
        let q = config.qwen4exp.as_ref().unwrap();
        assert_eq!(q.hc_lowrank, 256);
        assert_eq!(q.ngram_heads(), 16);
        assert_eq!(q.ngram_head_embed_dim(), 128);
        assert_eq!(q.ple_checkpoint_layers(), vec![1]);
        assert_eq!(q.vision.as_ref().unwrap().out_hidden_size, 2048);
    }

    #[test]
    fn pack_resolves_by_alias_and_matches_the_artifact_config() {
        for alias in PACK.aliases {
            assert_eq!(by_alias(alias).unwrap().family, "qwen4_moe");
        }
        let config = artifact_config();
        assert_eq!(for_config(&config).unwrap().family, "qwen4_moe");
        PACK.compile_plan(&config).unwrap();
    }

    /// Census gate: the config-derived expected map reproduces the banked artifact census
    /// EXACTLY (names, dtypes, shapes) and the contract BINDS it.
    #[test]
    fn census_matches_the_banked_artifact_and_the_contract_binds_it() {
        let config = artifact_config();
        let text = std::fs::read_to_string(format!("{RAW}/census-names.tsv"))
            .expect("the tracked qwen4_moe tensor census is required");
        let mut artifact: BTreeMap<String, (String, Vec<u64>)> = BTreeMap::new();
        for line in text.lines().skip(1) {
            let mut cols = line.split('\t');
            let (Some(name), Some(dtype), Some(shape)) = (cols.next(), cols.next(), cols.next())
            else {
                panic!("malformed census fixture line: {line}");
            };
            let shape: Vec<u64> = shape
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse().expect("census shape"))
                .collect();
            artifact.insert(name.to_string(), (dtype.to_string(), shape));
        }
        assert_eq!(artifact.len(), 95_849, "banked census tensor count");

        let expected = qwen4_exp::expected_census_layout(&config, ARTIFACT_LAYOUT);
        let missing: Vec<_> = expected
            .keys()
            .filter(|k| !artifact.contains_key(*k))
            .take(20)
            .collect();
        let extra: Vec<_> = artifact
            .keys()
            .filter(|k| !expected.contains_key(*k))
            .take(20)
            .collect();
        assert!(missing.is_empty(), "derived-not-in-artifact: {missing:?}");
        assert!(extra.is_empty(), "artifact-not-derived: {extra:?}");
        for (name, spec) in &expected {
            let (dtype, shape) = &artifact[name];
            assert_eq!(spec.dtype, dtype, "{name} dtype");
            assert_eq!(&spec.shape, shape, "{name} shape");
        }

        let plan = PACK.compile_plan(&config).unwrap();
        let contract = PACK
            .compile_tensor_contract(
                &config,
                &plan,
                CheckpointDialect::HfSafetensors,
                ContractOptions::default(),
            )
            .unwrap();
        let dtype_bytes = |d: &str| -> u64 {
            match d {
                "BF16" => 2,
                "I64" => 8,
                "F32" => 4,
                "U8" | "F8_E4M3" => 1,
                other => panic!("unexpected artifact dtype {other}"),
            }
        };
        let is_sibling = |name: &str| {
            [".weight_scale", ".weight_scale_2", ".input_scale"]
                .iter()
                .any(|suffix| {
                    name.strip_suffix(suffix)
                        .is_some_and(|stem| artifact.contains_key(&format!("{stem}.weight")))
                })
        };
        let census: Vec<TensorCensusEntry> = artifact
            .iter()
            .filter(|(name, _)| !is_sibling(name))
            .map(|(name, (dtype, shape))| {
                let mut physical_bytes = shape.iter().product::<u64>() * dtype_bytes(dtype);
                let mut shape = shape.clone();
                let storage = match dtype.as_str() {
                    "BF16" => StorageLayout::Float(FloatType::Bf16),
                    "F32" => StorageLayout::Float(FloatType::F32),
                    "F8_E4M3" => StorageLayout::Float(FloatType::Fp8E4m3),
                    "I64" => StorageLayout::Integer(IntegerType::I64),
                    "U8" => {
                        let stem = name.strip_suffix(".weight").unwrap();
                        let auxiliaries: Vec<String> = [
                            format!("{stem}.weight_scale"),
                            format!("{stem}.weight_scale_2"),
                            format!("{stem}.input_scale"),
                        ]
                        .into_iter()
                        .filter(|s| artifact.contains_key(s))
                        .collect();
                        for s in &auxiliaries {
                            let (aux_dtype, aux_shape) = &artifact[s];
                            physical_bytes +=
                                aux_shape.iter().product::<u64>() * dtype_bytes(aux_dtype);
                        }
                        *shape.last_mut().unwrap() *= 2;
                        StorageLayout::Quantized(QuantLayout {
                            format: "NVFP4".into(),
                            block_shape: vec![16],
                            auxiliaries,
                        })
                    }
                    other => panic!("unexpected artifact dtype {other}"),
                };
                TensorCensusEntry {
                    name: name.clone(),
                    shape,
                    storage,
                    physical_bytes,
                }
            })
            .collect();
        let bound = contract.bind(&census).unwrap();
        assert_eq!(bound.tensors.len(), contract.requirements.len());

        // Spot checks: W4A16 experts carry no input_scale; the MTP experts are per-expert rows
        // at global layer 40; the FP8 table binds as one 128-shard bank plus its scale row.
        let gate0 = contract
            .requirements
            .iter()
            .find(|r| {
                r.id == TensorId::Expert {
                    layer: 0,
                    expert: 0,
                    tensor: ExpertTensor::Gate,
                }
            })
            .expect("per-expert gate row");
        assert_eq!(gate0.shape, vec![512, 2048]);
        assert_eq!(gate0.quant, QuantConstraint::Nvfp4);
        assert_eq!(
            gate0.auxiliaries.as_deref().unwrap(),
            [
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale",
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
            ]
        );
        let mtp_down = contract
            .requirements
            .iter()
            .find(|r| {
                r.id == TensorId::Expert {
                    layer: 40,
                    expert: 255,
                    tensor: ExpertTensor::Down,
                }
            })
            .expect("MTP per-expert down row");
        assert_eq!(
            mtp_down.names,
            ["mtp.layers.0.mlp.experts.255.down_proj.weight"]
        );
        assert_eq!(mtp_down.shape, vec![2048, 512]);
        let table = contract
            .requirements
            .iter()
            .find(|r| {
                r.id == TensorId::Family {
                    family: "qwen4_exp",
                    key: "trunk.layers.1.ple.ple_embedding.ngram_embedding".into(),
                }
            })
            .expect("ngram shard bank");
        assert_eq!(table.names.len(), 128);
        assert_eq!(table.shape, vec![1_250_028, 128]);
        assert_eq!(table.quant, QuantConstraint::ExactFloat(FloatType::Fp8E4m3));
        assert!(contract.requirements.iter().any(|r| r.names
            == ["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"]
            && r.quant == QuantConstraint::ExactFloat(FloatType::F32)
            && r.shape == vec![1]));
    }

    /// The official BF16 source (fused expert banks, sharded BF16 n-gram table) binds under
    /// [`source_contract`], and the probe tensor the binder keys on exists only in that layout.
    #[test]
    fn bf16_source_layout_binds_under_the_source_contract() {
        let config = artifact_config();
        let plan = PACK.compile_plan(&config).unwrap();
        let canonical = |name: &str| crate::source::canonical_hf_name(name);
        let source = qwen4_exp::expected_census_layout(&config, SOURCE_LAYOUT);
        assert!(source.keys().any(|k| canonical(k) == SOURCE_PROBE_TENSOR));
        let artifact = qwen4_exp::expected_census_layout(&config, ARTIFACT_LAYOUT);
        assert!(!artifact.keys().any(|k| canonical(k) == SOURCE_PROBE_TENSOR));

        let census: Vec<TensorCensusEntry> = source
            .iter()
            .map(|(name, spec)| {
                let (storage, bytes) = match spec.dtype {
                    "BF16" => (StorageLayout::Float(FloatType::Bf16), 2),
                    "I64" => (StorageLayout::Integer(IntegerType::I64), 8),
                    other => panic!("{name}: unexpected source dtype {other}"),
                };
                TensorCensusEntry {
                    name: canonical(name),
                    shape: spec.shape.clone(),
                    storage,
                    physical_bytes: spec.shape.iter().product::<u64>() * bytes,
                }
            })
            .collect();
        let mut contract =
            source_contract(&config, &plan, CheckpointDialect::HfSafetensors).unwrap();
        for requirement in &mut contract.requirements {
            for name in &mut requirement.names {
                *name = canonical(name);
            }
        }
        let bound = contract.bind(&census).unwrap();
        assert_eq!(bound.tensors.len(), contract.requirements.len());
    }
}
