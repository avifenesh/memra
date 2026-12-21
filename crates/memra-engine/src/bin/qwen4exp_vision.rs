//! Qwen4 image prompt probe: pre-rendered token ids whose image pad runs are already
//! expanded, plus the image files, through the qwen4_moe route's vision path (VisionTower ->
//! embedding overlay -> [t, h, w] rope). JSON lines in and out; per step the argmax and the
//! top-k logits, greedy or teacher-forced on given tokens.
//!
//! usage: qwen4exp_vision CHECKPOINT VISION_DIR [CHUNK]
//! case: {"name", "ids", "images": [path], "limit", "force": [ids], "topk", "dump": path,
//!        "table": bool}
//! `table` runs a text prompt through the multimodal table path (every row at its index on
//! all three axes, no overlay), which must reproduce the plain program bit for bit.
use memra_engine::Engine;
use memra_engine::qwen4exp_gpu::{self as q, LoadOptions, Qwen4ExpGpu, Qwen4Mm};
use memra_engine::vision::VisionTower;
use memra_engine::vision_pre::{VisionUnit, prep_image_bytes};
use serde_json::{Value, json};
use std::io::{self, BufRead};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn top(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut idx: Vec<u32> = (0..row.len() as u32).collect();
    let k = k.min(idx.len()).max(1);
    idx.select_nth_unstable_by(k - 1, |&a, &b| {
        row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b))
    });
    let mut out: Vec<(u32, f32)> = idx[..k].iter().map(|&i| (i, row[i as usize])).collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let path = Path::new(
        args.get(1)
            .ok_or("usage: qwen4exp_vision CHECKPOINT VISION_DIR [CHUNK]")?,
    );
    let vdir = Path::new(args.get(2).ok_or("missing VISION_DIR")?);
    let chunk: usize = args.get(3).map_or(Ok(256), |s| s.parse())?;
    q::apply_env_seams();
    let vocab_tok = memra_tokenizer::Tokenizer::from_hf_dir(path)?.vocab_size();
    let e = Engine::new(0)?;
    let t0 = Instant::now();
    let mut model = Qwen4ExpGpu::load_from_dir_with(
        &e,
        path,
        LoadOptions {
            exl3_trunk_bf16: std::env::var("MEMRA_Q4E_EXL3_TRUNK").as_deref() == Ok("bf16"),
            diet_at_load: true,
            ngram_mapped: true,
            load_mtp: false,
            ..Default::default()
        },
    )?
    .for_generation(&e, vocab_tok)?;
    if let Some(dir) = std::env::var_os("MEMRA_Q4E_NGRAM_NVFP4") {
        model.load_ngram_nvfp4(Path::new(&dir))?;
    }
    let tower = VisionTower::load(&e, vdir)?;
    println!(
        "{}",
        json!({"kind":"config","chunk":chunk,"load_s":t0.elapsed().as_secs_f64(),
               "seams":std::env::var("MEMRA_Q4E_SEAMS").unwrap_or_default()})
    );
    for line in io::stdin().lock().lines() {
        let case: Value = serde_json::from_str(&line?)?;
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone())?;
        let limit = case["limit"].as_u64().unwrap_or(32) as usize;
        let topk = case["topk"].as_u64().unwrap_or(20) as usize;
        let force: Option<Vec<u32>> = serde_json::from_value(case["force"].clone())?;
        let images: Vec<String> =
            serde_json::from_value(case.get("images").cloned().unwrap_or(json!([])))?;
        let table = case["table"] == true;
        // ablation: the vision rows with 1D positions (every row at its index)
        let flat = case["flat"] == true;
        let tc = Instant::now();
        let mut units = Vec::with_capacity(images.len());
        for p in &images {
            let prep = prep_image_bytes(&std::fs::read(p)?)?;
            units.push(VisionUnit { prep, video: None });
        }
        let mm = if !units.is_empty() {
            let mut m = Qwen4Mm::build(&e, &tower, &ids, &units, model.hidden())?;
            if let (Some(p), Some(ov)) = (case["dump_vision"].as_str(), m.overlay.as_ref()) {
                let rows = e.dtoh(&ov.rows)?;
                let raw: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(p, raw)?;
            }
            if flat {
                m.pos3 = (0..ids.len() as u32).map(|p| [p, p, p]).collect();
                m.delta = 0;
            }
            if let Some(p) = case["dump_pos"].as_str() {
                let mut raw: Vec<u8> = m
                    .pos3
                    .iter()
                    .flatten()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                raw.extend_from_slice(&m.delta.to_le_bytes());
                std::fs::write(p, raw)?;
            }
            Some(Arc::new(m))
        } else if table {
            let (pos3, delta) = Qwen4Mm::positions(ids.len(), &[])?;
            Some(Arc::new(Qwen4Mm {
                pos3,
                delta,
                overlay: None,
            }))
        } else {
            None
        };
        let grids: Vec<(usize, usize)> = units.iter().map(|u| (u.prep.gh, u.prep.gw)).collect();
        let delta = mm.as_ref().map_or(0, |m| m.delta);
        let steps = force.as_ref().map_or(limit, |f| f.len());
        let mut st = model.alloc_state_reserve(&e, ids.len() + steps + 8, chunk, None)?;
        model.set_multimodal(&mut st, mm)?;
        let tower_ms = tc.elapsed().as_secs_f64() * 1e3;
        let tp = Instant::now();
        let mut row = model.prefill_extend(&e, &ids, &mut st, chunk)?;
        let prefill_ms = tp.elapsed().as_secs_f64() * 1e3;
        if let Some(p) = case["dump"].as_str() {
            let raw: Vec<u8> = row[..vocab_tok]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            std::fs::write(p, raw)?;
        }
        let mut all = case["dump_all"]
            .as_str()
            .map(|p| std::fs::File::create(p).map(std::io::BufWriter::new))
            .transpose()?;
        let mut tokens = Vec::new();
        let mut argmax = Vec::new();
        let mut tops = Vec::new();
        for s in 0..steps {
            if let Some(f) = all.as_mut() {
                for v in &row[..vocab_tok] {
                    std::io::Write::write_all(f, &v.to_le_bytes())?;
                }
            }
            let tk = top(&row[..vocab_tok], topk);
            argmax.push(tk[0].0);
            tops.push(tk.iter().map(|&(i, l)| json!([i, l])).collect::<Vec<_>>());
            let next = force.as_ref().map_or(tk[0].0, |f| f[s]);
            tokens.push(next);
            if force.is_none() && next == 248044 {
                break;
            }
            if s + 1 < steps {
                row = model.decode_step(&e, next, &mut st)?;
            }
        }
        println!(
            "{}",
            json!({"kind":"case","name":case["name"],"prompt":ids.len(),"grids":grids,
                   "delta":delta,"tower_ms":tower_ms,"prefill_ms":prefill_ms,
                   "tokens":tokens,"argmax":argmax,"top":tops})
        );
    }
    Ok(())
}
