//! Layer-streamed F32 reference runner for the official `qwen4_moe` BF16 checkpoint
//! (`Qwen/Qwen4-35B-A3B`): the native side of `memra model verify checkpoint`.
//!
//! Usage: `qwen4_moe_checkpoint_runner <source_dir> <token_id>...` with
//! `MEMRA_ORACLE_OUT=<tsv path>`. The census is bound through the pack's source contract
//! (fail closed on any missing, extra-required or mis-shaped tensor), global tensors load
//! once, and each trunk layer's tensors load only for its own step. Text trunk only: the MTP
//! block and the vision tower are bound but not executed. This is an offline numerical
//! oracle driver; it registers no support and serves nothing.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

use memra_gguf::config::{HfConfig, ModelConfig};
use memra_gguf::model_packs;
use memra_gguf::safetensors::StModel;
use memra_gguf::tensor_contract::{
    CheckpointDialect, FloatType, IntegerType, StorageLayout, TensorCensusEntry, TensorOwner,
};
use memra_reference::StreamedTrunkExecution;
use memra_reference::qwen4exp_weights::load_reference_weights;

type Fail = Box<dyn std::error::Error>;

fn main() {
    if let Err(error) = run() {
        eprintln!("qwen4_moe_checkpoint_runner: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Fail> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, tokens) = args.split_first().ok_or(
        "usage: qwen4_moe_checkpoint_runner <source_dir> <token_id>... \
         (MEMRA_ORACLE_OUT=<tsv path>)",
    )?;
    if tokens.is_empty() {
        return Err("at least one token id is required".into());
    }
    if tokens.len() > 128 {
        return Err("reference parity runner accepts at most 128 input tokens".into());
    }
    let token_ids: Vec<u32> = tokens
        .iter()
        .map(|token| token.parse::<u32>())
        .collect::<Result<_, _>>()?;
    let out = std::env::var_os("MEMRA_ORACLE_OUT")
        .ok_or("MEMRA_ORACLE_OUT must name the output TSV path")?;
    run_checkpoint(Path::new(dir), &token_ids, Path::new(&out))
}

fn run_checkpoint(dir: &Path, token_ids: &[u32], out: &Path) -> Result<(), Fail> {
    if out.exists() {
        return Err(format!("refusing to overwrite {}", out.display()).into());
    }
    let started = Instant::now();
    let config_text = std::fs::read_to_string(dir.join("config.json"))?;
    let config = ModelConfig::from_hf(&HfConfig::try_parse(&config_text)?);
    let pack = model_packs::by_alias("qwen4_moe").ok_or("the qwen4_moe pack is unavailable")?;
    if model_packs::for_config(&config).map(|pack| pack.family) != Some("qwen4_moe") {
        return Err("config does not resolve to the qwen4_moe pack".into());
    }
    let plan = pack.compile_plan(&config)?;
    let contract =
        model_packs::qwen4_moe::source_contract(&config, &plan, CheckpointDialect::HfSafetensors)?;
    let st = StModel::open(dir)?;
    let census: Vec<TensorCensusEntry> = st
        .names()
        .map(|name| {
            let (info, bytes) = st.raw(name).ok_or("census name does not resolve")?;
            let storage = match info.dtype.as_str() {
                "BF16" => StorageLayout::Float(FloatType::Bf16),
                "F32" => StorageLayout::Float(FloatType::F32),
                "I64" => StorageLayout::Integer(IntegerType::I64),
                other => return Err(format!("{name}: unexpected source dtype {other}")),
            };
            Ok(TensorCensusEntry {
                name: name.clone(),
                shape: info.shape.clone(),
                storage,
                physical_bytes: bytes.len() as u64,
            })
        })
        .collect::<Result<_, String>>()?;
    let bound = contract.bind(&census)?;
    eprintln!(
        "source contract bound {} requirements over {} checkpoint tensors",
        bound.tensors.len(),
        census.len()
    );
    drop(bound);

    let globals = load_reference_weights(
        &st,
        &config,
        contract
            .requirements
            .iter()
            .filter(|requirement| requirement.owner == TensorOwner::Global),
    );
    eprintln!(
        "{} global tensors loaded in {:.1}s",
        globals.len(),
        started.elapsed().as_secs_f32()
    );

    let mut cursor = StreamedTrunkExecution::begin(&plan, &globals, token_ids)?;
    while let Some(layer) = cursor.next_layer() {
        let index = layer.index;
        let load_started = Instant::now();
        let weights = load_reference_weights(
            &st,
            &config,
            contract
                .requirements
                .iter()
                .filter(|requirement| requirement.owner == TensorOwner::Layer(index)),
        );
        eprintln!(
            "layer {index}: {} tensors loaded in {:.1}s",
            weights.len(),
            load_started.elapsed().as_secs_f32()
        );
        let step_started = Instant::now();
        cursor.step(&weights)?;
        eprintln!(
            "layer {index}: reference executed in {:.1}s",
            step_started.elapsed().as_secs_f32()
        );
    }
    let result = cursor.finish(&globals)?;
    let last = (result.tokens - 1) * result.vocab;
    let logits = &result.logits[last..last + result.vocab];
    let mut text = String::with_capacity(result.vocab * 20 + 256);
    text.push_str("format\tmemra-checkpoint-oracle-v1\n");
    text.push_str("engine\tmemra-reference-fp32\n");
    text.push_str("numeric_class\tsource-weights-float32-accumulation\n");
    writeln!(
        text,
        "tokens\t{}",
        token_ids
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    )?;
    writeln!(text, "vocab\t{}", result.vocab)?;
    for (index, value) in logits.iter().enumerate() {
        writeln!(text, "logit\t{index}\t{:08x}", value.to_bits())?;
    }
    let tmp = out.with_file_name(format!(
        "{}.tmp",
        out.file_name()
            .ok_or("MEMRA_ORACLE_OUT must end in a file name")?
            .to_string_lossy()
    ));
    let mut staged = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    staged.write_all(text.as_bytes())?;
    staged.sync_all()?;
    drop(staged);
    std::fs::rename(&tmp, out)?;
    eprintln!(
        "wrote {} last-position logits in {:.1}s",
        logits.len(),
        started.elapsed().as_secs_f32()
    );
    Ok(())
}
