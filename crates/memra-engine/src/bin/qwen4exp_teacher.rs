//! Drafter-training teacher: the served Qwen4 checkpoint prefills token sequences and
//! writes, per position, the DFlash2 tap columns (bf16) and the target's top-K logits.
//!
//! usage: qwen4exp_teacher CHECKPOINT DFLASH2_DIR OUT_DIR [CHUNK=1024] [K=20]
//! stdin: one JSON object per line, {"id": "...", "ids": [u32, ...]}
//! writes OUT_DIR/<id>.taps (bf16 [t, taps*hidden]) and OUT_DIR/<id>.topk ([t, K] u32 ids then
//! [t, K] f32 logits); stdout: one JSON line per request, {"id", "rows", "width", "k", "ms"}.
use memra_engine::Engine;
use memra_engine::qwen4exp_gpu::{self as q, LoadOptions, Qwen4ExpGpu};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err("usage: qwen4exp_teacher CHECKPOINT DFLASH2_DIR OUT_DIR [CHUNK] [K]".into());
    }
    let path = Path::new(&args[1]);
    let out = Path::new(&args[3]);
    let chunk: usize = args.get(4).map_or(Ok(1024), |s| s.parse())?;
    let k: usize = args.get(5).map_or(Ok(20), |s| s.parse())?;
    std::fs::create_dir_all(out)?;
    q::apply_env_seams();
    // Prompt prefill in serving rides the grouped MoE program; keep it with all-row heads.
    q::set_prefill_grouped_all(true);
    let vocab = memra_tokenizer::Tokenizer::from_hf_dir(path)?.vocab_size();
    let e = Engine::new(0)?;
    let model = Qwen4ExpGpu::load_from_dir_with(
        &e,
        path,
        LoadOptions {
            // the served trunk program (MEMRA_Q4E_EXL3_TRUNK=bf16 in the serving env)
            exl3_trunk_bf16: std::env::var("MEMRA_Q4E_EXL3_TRUNK").as_deref() == Ok("bf16"),
            diet_at_load: true,
            ngram_mapped: true,
            ..Default::default()
        },
    )?
    .for_generation(&e, vocab)?;
    let draft = memra_engine::dflash::DflashDraft::load_causal_dflash2(&e, Path::new(&args[2]))?;
    println!("{}", json!({"kind": "ready", "chunk": chunk, "k": k}));
    io::stdout().flush()?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let case: Value = serde_json::from_str(&line)?;
        let id = case["id"].as_str().ok_or("missing id")?.to_string();
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone())?;
        if ids.is_empty() || ids.iter().any(|&t| t as usize >= vocab) {
            return Err(format!("{id}: invalid ids").into());
        }
        let t0 = Instant::now();
        let mut state = model.alloc_state_reserve(&e, ids.len() + 8, chunk, None)?;
        let (taps, top) = model.teacher_rows(&e, &ids, &mut state, chunk, &draft, k)?;
        drop(state);
        let width = taps.len() / ids.len();
        let mut tb = Vec::with_capacity(taps.len() * 2);
        for v in &taps {
            // round to nearest even bf16
            let b = v.to_bits();
            let r = b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16;
            tb.extend_from_slice(&(r as u16).to_le_bytes());
        }
        std::fs::write(out.join(format!("{id}.taps.tmp")), &tb)?;
        std::fs::rename(
            out.join(format!("{id}.taps.tmp")),
            out.join(format!("{id}.taps")),
        )?;
        let mut kb = Vec::with_capacity(top.len() * 8);
        for (i, _) in &top {
            kb.extend_from_slice(&i.to_le_bytes());
        }
        for (_, v) in &top {
            kb.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(out.join(format!("{id}.topk.tmp")), &kb)?;
        std::fs::rename(
            out.join(format!("{id}.topk.tmp")),
            out.join(format!("{id}.topk")),
        )?;
        println!(
            "{}",
            json!({"id": id, "rows": ids.len(), "width": width, "k": k, "ms": t0.elapsed().as_secs_f64() * 1e3})
        );
        io::stdout().flush()?;
    }
    Ok(())
}
