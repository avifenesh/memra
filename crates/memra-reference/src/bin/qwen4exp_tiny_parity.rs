//! qwen4_exp tiny cross-oracle parity gate (CPU-only).
//!
//! Opens a tiny HF safetensors checkpoint through the REAL qwen4_exp path
//! config parse -> pack -> plan -> census-gated tensor contract bind: loads the
//! bound tensors into `ReferenceWeights` (applying the contract's declared
//! transforms plus the family (1+w) norm fold), executes `memra_reference::execute`
//! on the golden token ids, and compares per-layer wide hidden states, final
//! logits, and the MTP block against transformers goldens
//! (research/qwen4exp-bringup-20260829/tinyparity/dump-hf-goldens.py).
//!
//! Usage: qwen4exp_tiny_parity <ckpt_dir> <goldens.bin> [<goldens.bin> ...]
//!
//! Goldens container (little-endian): magic "Q48FNTP1", u32 record count, then
//! per record: u32 name_len, name utf-8, u8 dtype (0=f32 | 1=i64), u32 ndim,
//! ndim x u64 dims, raw payload.

use memra_gguf::config::{HfConfig, ModelConfig};
use memra_gguf::safetensors::StModel;
use memra_gguf::tensor_contract::{
    CheckpointDialect, ContractOptions, FloatType, IntegerType, StorageLayout, TensorCensusEntry,
};
use memra_reference::execute;
use memra_reference::qwen4exp_weights::load_reference_weights;
use std::collections::BTreeMap;

// f32 HF run vs f32 reference on identical BF16-rounded weights: the residual is
// pure op-order noise. Measured envelope on the 4 seeded probes (2026-08-29):
// max_abs 2.015e-5, max_rel 1.566e-3: thresholds carry ~2-5x headroom.
const MAX_ABS: f32 = 1e-4;
const MAX_REL: f32 = 3e-3;
const REL_FLOOR: f32 = 1e-2;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let ckpt = args
        .next()
        .expect("usage: qwen4exp_tiny_parity <ckpt_dir> <goldens.bin>...");
    let goldens: Vec<String> = args.collect();
    assert!(
        !goldens.is_empty(),
        "usage: qwen4exp_tiny_parity <ckpt_dir> <goldens.bin>..."
    );

    let dir = std::path::Path::new(&ckpt);
    let config_json =
        std::fs::read_to_string(dir.join("config.json")).expect("checkpoint config.json");
    let cfg = ModelConfig::from_hf(&HfConfig::try_parse(&config_json)?);
    let pack = memra_gguf::model_packs::for_config(&cfg)
        .expect("qwen4_exp pack must match the tiny config");
    assert_eq!(pack.family, "qwen4_exp", "pack resolution");
    let plan = pack.compile_plan(&cfg).expect("plan compiles");
    let contract = pack
        .compile_tensor_contract(
            &cfg,
            &plan,
            CheckpointDialect::HfSafetensors,
            ContractOptions::default(),
        )
        .expect("tensor contract compiles");

    // Census straight from the safetensors header: the same evidence a real
    // artifact presents. bind() fails on missing, extra, mis-shaped, or
    // mis-typed tensors; that IS the census gate.
    let st = StModel::open(dir).expect("open safetensors");
    let census: Vec<TensorCensusEntry> = st
        .names()
        .map(|name| {
            let (info, bytes) = st.raw(name).expect("census name resolves");
            TensorCensusEntry {
                name: name.clone(),
                shape: info.shape.clone(),
                storage: match info.dtype.as_str() {
                    "BF16" => StorageLayout::Float(FloatType::Bf16),
                    "F32" => StorageLayout::Float(FloatType::F32),
                    "I64" => StorageLayout::Integer(IntegerType::I64),
                    other => panic!("unexpected tiny-checkpoint dtype {other}"),
                },
                // Exact checkpoint bytes for this row, straight from the header's
                // data_offsets extent — the same evidence a real artifact presents.
                physical_bytes: bytes.len() as u64,
            }
        })
        .collect();
    let bound = contract.bind(&census).unwrap_or_else(|error| {
        panic!("census-gated contract bind FAILED: {error:?}");
    });
    println!(
        "contract bind: {} requirements over {} checkpoint tensors: OK",
        bound.tensors.len(),
        census.len()
    );

    let weights = load_reference_weights(&st, &cfg, &contract.requirements);

    let mut failures = 0usize;
    for path in &goldens {
        let records = read_goldens(path);
        let token_ids: Vec<u32> = records
            .get("token_ids")
            .expect("goldens carry token_ids")
            .ints
            .as_ref()
            .expect("token_ids are i64")
            .iter()
            .map(|&t| u32::try_from(t).expect("token id fits u32"))
            .collect();
        println!("\n== probe {path} ({} tokens) ==", token_ids.len());
        let output = execute(&plan, &weights, &token_ids).expect("reference executes");

        for (layer, hidden) in output.layer_hidden.iter().enumerate() {
            let name = format!("layer_hidden.{layer}");
            failures += compare(&name, records.get(&name), hidden);
        }
        failures += compare("logits", records.get("logits"), &output.logits);
        if let Some(golden) = records.get("logits") {
            let vocab = output.vocab;
            let last = &output.logits[(output.tokens - 1) * vocab..];
            let golden_last = &golden.data[(output.tokens - 1) * vocab..];
            let ours = argmax(last);
            let theirs = argmax(golden_last);
            if ours != theirs {
                println!("  FAIL logits argmax(last token): ref {ours} vs hf {theirs}");
                failures += 1;
            } else {
                println!("  OK   logits argmax(last token) = {ours}");
            }
        }
        let mtp = output.mtp.first().expect("plan carries one MTP block");
        failures += compare("mtp_hidden", records.get("mtp_hidden"), &mtp.hidden);
        failures += compare("mtp_logits", records.get("mtp_logits"), &mtp.logits);
    }

    if failures > 0 {
        eprintln!("\nTINY PARITY FAILED: {failures} comparison(s) out of tolerance");
        std::process::exit(1);
    }
    println!("\nTINY PARITY PASSED (max_abs<= {MAX_ABS}, max_rel <= {MAX_REL})");
    Ok(())
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (index, &value) in values.iter().enumerate() {
        if value > values[best] {
            best = index;
        }
    }
    best
}

/// Compare one golden record against the reference tensor; prints the measured
/// extrema and returns 1 on a tolerance violation.
fn compare(name: &str, golden: Option<&Record>, ours: &[f32]) -> usize {
    let Some(golden) = golden else {
        println!("  SKIP {name}: no golden record");
        return 0;
    };
    if golden.data.len() != ours.len() {
        println!(
            "  FAIL {name}: golden has {} elements, reference {}",
            golden.data.len(),
            ours.len()
        );
        return 1;
    }
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    let mut at = 0usize;
    for (index, (&theirs, &mine)) in golden.data.iter().zip(ours).enumerate() {
        let abs = (theirs - mine).abs();
        let rel = abs / theirs.abs().max(mine.abs()).max(REL_FLOOR);
        if abs > max_abs {
            max_abs = abs;
            at = index;
        }
        max_rel = max_rel.max(rel);
    }
    let ok = max_abs <= MAX_ABS && max_rel <= MAX_REL;
    println!(
        "  {} {name}: max_abs={max_abs:.3e} max_rel={max_rel:.3e} (worst at flat index {at}: hf {} vs ref {})",
        if ok { "OK  " } else { "FAIL" },
        golden.data[at],
        ours[at],
    );
    usize::from(!ok)
}

// ---------------------------------------------------------------------------
// checkpoint -> ReferenceWeights
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// goldens container
// ---------------------------------------------------------------------------

struct Record {
    data: Vec<f32>,
    ints: Option<Vec<i64>>,
}

fn read_goldens(path: &str) -> BTreeMap<String, Record> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read goldens {path}: {e}"));
    let mut cursor = 0usize;
    let take = |cursor: &mut usize, n: usize| -> &[u8] {
        let slice = &bytes[*cursor..*cursor + n];
        *cursor += n;
        slice
    };
    assert_eq!(take(&mut cursor, 8), b"Q48FNTP1", "goldens magic");
    let count = u32::from_le_bytes(take(&mut cursor, 4).try_into().unwrap()) as usize;
    let mut records = BTreeMap::new();
    for _ in 0..count {
        let name_len = u32::from_le_bytes(take(&mut cursor, 4).try_into().unwrap()) as usize;
        let name = String::from_utf8(take(&mut cursor, name_len).to_vec()).expect("record name");
        let dtype = take(&mut cursor, 1)[0];
        let ndim = u32::from_le_bytes(take(&mut cursor, 4).try_into().unwrap()) as usize;
        let mut elements = 1usize;
        for _ in 0..ndim {
            elements *= u64::from_le_bytes(take(&mut cursor, 8).try_into().unwrap()) as usize;
        }
        let record = match dtype {
            0 => Record {
                data: take(&mut cursor, elements * 4)
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
                ints: None,
            },
            1 => Record {
                data: Vec::new(),
                ints: Some(
                    take(&mut cursor, elements * 8)
                        .chunks_exact(8)
                        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                ),
            },
            other => panic!("unknown goldens dtype tag {other}"),
        };
        records.insert(name, record);
    }
    assert_eq!(cursor, bytes.len(), "goldens trailing bytes");
    records
}
