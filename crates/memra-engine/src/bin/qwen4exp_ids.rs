//! Greedy, fresh-state Qwen4 probe over pre-rendered token IDs. JSON lines
//! in/out; a separate elapsed time excludes state allocation and tokenization.
use memra_engine::Engine;
use memra_engine::qwen4exp_gpu::{self as q, LoadOptions, Qwen4ExpGpu, SpecOpts};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead},
    path::Path,
    time::Instant,
};

// For a parallel drafter the prefix is what matters: slot j is useful
// only if every earlier token passes. Always keep at least one proposal
// so the target uses the ordinary multi-row verifier and rewind path.
fn prefix_len(q: &[f32], cutoff: f32) -> usize {
    let mut score = 1.0;
    for (i, &p) in q.iter().enumerate() {
        score *= p;
        if score < cutoff {
            return i.max(1);
        }
    }
    q.len()
}

// Same cost model as Tether v4: one guaranteed token plus the sum of
// cumulative prefix probabilities. Clamp the winning width to at least two
// (or one on short tails), and prefer the shorter block on equal rates.
fn best_rate_len(q: &[f32], fixed: f32) -> usize {
    let (mut survival, mut expected) = (1.0, 1.0);
    let (mut best, mut depth) = (0.0, 1);
    for (i, &p) in q.iter().enumerate() {
        survival *= p;
        expected += survival;
        let rate = expected / (fixed + (i + 1) as f32);
        if rate > best {
            best = rate;
            depth = i + 1;
        }
    }
    depth.max(2).min(q.len())
}

// The CUDA async pool can retain pages. Separate live allocations from
// reservations and from the board-wide free-memory samples below.
fn pool_sample(e: &Engine) -> Option<Value> {
    let (reserved, used) = e.pool_reserved_used();
    let (peak_reserved, peak_used) = e.pool_high_water_reset_checked()?;
    Some(
        json!({"reserved":reserved,"used":used,"peak_reserved":peak_reserved,"peak_used":peak_used}),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() == 2 && args[1] == "--verify-conv-gate" {
        return q::verify_conv::gate(&Engine::new(0)?);
    }
    if args.len() == 2 && args[1] == "--verify-glu-gate" {
        let e = Engine::new(0)?;
        println!("{}", q::gate_exl3_routed(&e)?);
        return q::verify_glu::gate(&e);
    }
    let path = Path::new(args.get(1).ok_or(
        "usage: qwen4exp_ids CHECKPOINT [DEPTH] [CHUNK] [DRAFT_IDS | --dflash2 DIR | --tether DIR | --mtp-defer]",
    )?);
    let depth: usize = args.get(2).map_or(Ok(0), |s| s.parse())?;
    let chunk: usize = args.get(3).map_or(Ok(256), |s| s.parse())?;
    let tether = args.get(4).is_some_and(|s| s == "--tether");
    let defer = args.get(4).is_some_and(|s| s == "--mtp-defer");
    let block = tether || args.get(4).is_some_and(|s| s == "--dflash2");
    if chunk == 0
        || depth > 8
        || (args.len() >= 5 && depth == 0)
        || (block && (args.len() != 6 || (!tether && depth > 7)))
        || (!block && args.len() > 5)
    {
        return Err("invalid chunk or draft depth".into());
    }
    q::apply_env_seams();
    let tokens_in_vocab = memra_tokenizer::Tokenizer::from_hf_dir(path)?.vocab_size();
    let e = Engine::new(0)?;
    let start = Instant::now();
    let exl3_trunk_bf16 = std::env::var("MEMRA_Q4E_EXL3_TRUNK").as_deref() == Ok("bf16");
    let load_mtp = depth > 0 && !block;
    let mut model = Qwen4ExpGpu::load_from_dir_with(
        &e,
        path,
        LoadOptions {
            exl3_trunk_bf16,
            diet_at_load: true,
            ngram_mapped: true,
            load_mtp,
            ..Default::default()
        },
    )?
    .for_generation(&e, tokens_in_vocab)?;
    if model.has_mtp() != load_mtp {
        return Err("loaded MTP block does not match selected drafter".into());
    }
    let target_pool = pool_sample(&e);
    let mut t4 = if tether {
        Some(q::Tether::load(&e, Path::new(&args[5]))?)
    } else {
        None
    };
    if let (Some(t), Some(file)) = (t4.as_mut(), std::env::var_os("MEMRA_Q4E_TETHER_TRIM")) {
        let ids = std::fs::read_to_string(file)?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<u32>, _>>()?;
        t.arm_trim(&e, &model, &ids)?;
    }
    let d2 = if block && !tether {
        Some(memra_engine::dflash::DflashDraft::load_causal_dflash2(
            &e,
            Path::new(&args[5]),
        )?)
    } else {
        None
    };
    // DFlash2 candidates over a trimmed head (same id-list format as the Tether trim).
    let d2trim = match (d2.as_ref(), std::env::var_os("MEMRA_Q4E_D2_TRIM")) {
        (Some(_), Some(file)) => {
            let ids = std::fs::read_to_string(file)?
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<Vec<u32>, _>>()?;
            Some(q::HeadTrim::build(&e, &model, &ids, "d2-trim")?)
        }
        _ => None,
    };
    if defer {
        model.arm_spec_devchain(&e)?;
    } else if let Some(file) = args.get(4).filter(|_| !block) {
        let ids = std::fs::read_to_string(file)?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<u32>, _>>()?;
        model.build_draft_trim(&e, &ids)?;
    }
    if let Some(dir) = std::env::var_os("MEMRA_Q4E_NGRAM_NVFP4") {
        model.load_ngram_nvfp4(Path::new(&dir))?;
    }
    let (free, total) = e.ctx().mem_get_info()?;
    let loaded_pool = pool_sample(&e);
    println!(
        "{}",
        json!({"kind":"config","depth":depth,"chunk":chunk,"load_s":start.elapsed().as_secs_f64(),
        "target_pool_bytes":target_pool,"loaded_pool_bytes":loaded_pool,
        "tf32_override":std::env::var("NVIDIA_TF32_OVERRIDE").ok(),
        "mtp_defer":defer,"mtp_loaded":model.has_mtp(),
        "drafter":if tether {"tether-v4"} else if block {"dflash2"} else if depth>0 {"mtp"} else {"none"},
        "tokens_in_vocab":tokens_in_vocab,"draft_width":model.draft_logits_width(),"exl3_trunk_bf16":exl3_trunk_bf16,"free_bytes":free,"total_bytes":total,"seams":std::env::var("MEMRA_Q4E_SEAMS").unwrap_or_default()})
    );
    for line in io::stdin().lock().lines() {
        let case: Value = serde_json::from_str(&line?)?;
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone())?;
        let limit: usize = serde_json::from_value(case["limit"].clone())?;
        let adaptive: bool =
            serde_json::from_value(case.get("adaptive").cloned().unwrap_or(json!(false)))?;
        let cutoff: f32 =
            serde_json::from_value(case.get("cutoff").cloned().unwrap_or(json!(0.0)))?;
        let fixed: Option<f32> = serde_json::from_value(case["fixed_cost"].clone())?;
        let verify_conv: bool =
            serde_json::from_value(case.get("verify_conv").cloned().unwrap_or(json!(false)))?;
        let inspect: bool =
            serde_json::from_value(case.get("inspect").cloned().unwrap_or(json!(false)))?;
        let verify_graph: bool =
            serde_json::from_value(case.get("verify_graph").cloned().unwrap_or(json!(false)))?;
        let glu: bool =
            serde_json::from_value(case.get("verify_glu").cloned().unwrap_or(json!(false)))?;
        if glu && (depth == 0 || inspect) {
            return Err("EXL3 verifier probe requires MTP or Tether".into());
        }
        q::verify_glu::arm(glu)?;
        let graph: bool =
            serde_json::from_value(case.get("draft_graph").cloned().unwrap_or(json!(false)))?;
        let audit: bool =
            serde_json::from_value(case.get("audit_graph").cloned().unwrap_or(json!(false)))?;
        if !(0.0..=1.0).contains(&cutoff)
            || (graph && (!tether || inspect || adaptive))
            || (audit && !graph)
            || (depth == 0 && (adaptive || cutoff > 0.0 || verify_conv))
            || (verify_graph && (depth == 0 || inspect || defer))
            || (verify_conv && inspect)
            || fixed.is_some_and(|c| depth == 0 || !c.is_finite() || c <= 0.0 || cutoff > 0.0)
            || (inspect && (!tether || adaptive || cutoff > 0.0 || fixed.is_some()))
        {
            return Err("invalid speculative admission policy".into());
        }
        let capacity = ids
            .len()
            .checked_add(limit)
            .and_then(|n| n.checked_add(depth + 4))
            .ok_or("length overflow")?;
        if ids.is_empty()
            || limit == 0
            || capacity > model.plan.context_length as usize
            || ids.iter().any(|&id| id as usize >= tokens_in_vocab)
        {
            return Err("invalid request".into());
        }
        // Reset after the preceding request's state has gone out of scope.
        e.pool_high_water_reset_checked();
        let mut state = model.alloc_state_reserve(&e, capacity, chunk, None)?;
        if std::env::var_os("MEMRA_Q4E_MEM_REPORT").is_some() {
            let (reserved, used) = e.pool_reserved_used();
            let (free, total) = e.ctx().mem_get_info().unwrap_or((0, 0));
            eprintln!(
                "[mem] state {capacity} rows: pool reserved {:.2} GiB used {:.2} GiB, device free {:.2} of {:.2} GiB",
                reserved as f64 / (1u64 << 30) as f64,
                used as f64 / (1u64 << 30) as f64,
                free as f64 / (1u64 << 30) as f64,
                total as f64 / (1u64 << 30) as f64
            );
        }
        // Teacher-forced scoring (Ada lane): the prefix [0, from) through chunked prefill, then
        // every later position in forwards of `score.chunk` (<= 12) rows, so the decode and
        // verify programs produce the logits. Rows go to `score.out` as f32 [rows, vocab];
        // row i predicts ids[from + i + 1].
        if let Some(sc) = case.get("score") {
            let from = sc["from"].as_u64().ok_or("score.from")? as usize;
            let step = sc.get("chunk").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
            let out = sc["out"].as_str().ok_or("score.out")?;
            if from == 0 || from >= ids.len() || step == 0 || step > 12 {
                return Err("invalid score request".into());
            }
            model.prefill_extend(&e, &ids[..from], &mut state, chunk)?;
            let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
            let (mut pos, mut rows) = (from, 0usize);
            while pos < ids.len() {
                let end = (pos + step).min(ids.len());
                let logits = model.prefill(&e, &ids[pos..end], &mut state)?;
                for v in &logits {
                    std::io::Write::write_all(&mut f, &v.to_le_bytes())?;
                }
                rows += end - pos;
                pos = end;
            }
            std::io::Write::flush(&mut f)?;
            println!(
                "{}",
                json!({"kind":"score","rows":rows,"vocab":model.vocab(),"from":from,"out":out})
            );
            continue;
        }
        if verify_graph {
            model.arm_verify_graph(&mut state)?;
        }
        let mut draft = if depth > 0 && !block {
            Some(model.mtp_state(&e, capacity)?)
        } else {
            None
        };
        // Provider sampling for the run (`temperature` > 0 with `top_k` 1..=32, `top_p`,
        // `seed`); greedy otherwise.
        let temperature = case
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32;
        let mut sampler = q::Q4eSampler::new(
            temperature,
            case.get("top_p").and_then(Value::as_f64).unwrap_or(1.0) as f32,
            case.get("top_k").and_then(Value::as_u64).unwrap_or(0) as usize,
            case.get("seed").and_then(Value::as_u64).unwrap_or(1),
        )
        .with_presence(
            case.get("presence_penalty")
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32,
        );
        let sampled = !sampler.greedy();
        if sampled && sampler.topk().is_none() {
            return Err("a sampled case needs top_k in 1..=32".into());
        }
        let mut tokens = Vec::with_capacity(limit);
        let mut stats = Value::Null;
        let mut times = Vec::new();
        let mut widths = Vec::new();
        let mut trace = Vec::new();
        let profile = case["profile"] == true;
        q::verify_conv::arm(verify_conv)?;
        if profile {
            cudarc::driver::profiler_start()?;
        }
        let start = Instant::now();
        let report = if inspect {
            model.arm_tether(&e, &mut state, t4.as_ref().unwrap(), depth, chunk)?;
            None
        } else if let Some(draft) = d2
            .as_ref()
            .map(|d| q::BlockDraft::DFlash2(d, d2trim.as_ref()))
            .or_else(|| t4.as_ref().map(q::BlockDraft::Tether))
        {
            Some(model.block_generate_probe(
                &e,
                draft,
                &ids,
                limit,
                depth,
                &mut state,
                chunk,
                &[248046, 248044],
                adaptive,
                graph,
                audit,
                |q| {
                    let keep = fixed.map_or_else(|| prefix_len(q, cutoff), |c| best_rate_len(q, c));
                    widths.push((q.len(), keep));
                    keep
                },
                sampled.then_some(&mut sampler),
            )?)
        } else if let Some(ds) = &mut draft {
            Some(model.spec_generate_ext(
                &e,
                &e,
                &ids,
                limit,
                depth,
                &mut state,
                ds,
                None,
                SpecOpts {
                    adapt_k_lo: adaptive.then_some(1),
                    pmin: cutoff,
                    defer,
                    prefill_chunk: Some(chunk),
                    wide_ring: Some(4 * chunk),
                    stop_ids: Some([248046, 248044]),
                    ..Default::default()
                },
                None,
            )?)
        } else {
            None
        };
        if let Some(report) = report {
            tokens = report.tokens;
            stats = json!({"accepted":report.accepted,"drafted":report.drafted,"rounds":report.rounds,
                "verify_conv_launches":q::verify_conv::dispatches(),
                "verify_glu_banks":q::verify_glu::dispatches(),
                "draft_graph":graph,"audit_graph":audit,"draft_graph_rounds":report.draft_graph_rounds,
                "verify_graph":state.verify_graph_stats(),
                "adaptive":adaptive,"cutoff":cutoff,"fixed_cost":fixed,"block_widths":widths,
                "guard_stops":report.guard_stops,"zero_draft_rounds":report.zero_draft_rounds,
                "rewind_ms":report.rewind_ms,"chain_ms":report.chain_ms,"replay_ms":report.replay_ms,
                "accept_hist":report.accept_hist,"plain_steps":report.plain_steps,"lookup_rounds":report.lookup_rounds,
                "prefill_ms":report.prefill_ms,"first_token_ms":report.first_token_ms,"draft_ms":report.draft_ms,"verify_ms":report.verify_ms,
                "round_wall_ms":report.round_wall,"draft_prefill_ms":report.draft_prefill_ms});
        } else {
            let logits = model.prefill_extend(&e, &ids, &mut state, chunk)?;
            if logits.len() != model.plan.vocab_size as usize
                || !logits[..tokens_in_vocab].iter().all(|x| x.is_finite())
                || logits[tokens_in_vocab..]
                    .iter()
                    .any(|&x| x != f32::NEG_INFINITY)
            {
                return Err("invalid prefill logits".into());
            }
            let mut next = if sampled {
                let t = sampler.sample_row(&logits);
                sampler.observe(t);
                t
            } else {
                logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                    .unwrap()
                    .0 as u32
            };
            loop {
                tokens.push(next);
                times.push(start.elapsed().as_secs_f64());
                if tokens.len() == limit || matches!(next, 248046 | 248044) {
                    break;
                }
                if inspect {
                    let pick = t4
                        .as_ref()
                        .unwrap()
                        .inspect_selection(&e, &model, &mut state, next, depth)?;
                    trace.push(
                        json!({"path":pick.path,"q":pick.confidence,"candidates":pick.candidates}),
                    );
                }
                let top =
                    model.decode_step_topk(&e, next, &mut state, sampler.topk().unwrap_or(1))?;
                if top.is_empty() || !top[0].1.is_finite() {
                    return Err("invalid decode logits".into());
                }
                next = if sampled {
                    let t = sampler.sample_topk(&top);
                    sampler.observe(t);
                    t
                } else {
                    top[0].0
                };
            }
        }
        let wall = start.elapsed().as_secs_f64();
        if profile {
            cudarc::driver::profiler_stop()?;
        }
        let processed = tokens.len();
        let stop = tokens.iter().position(|id| matches!(id, 248046 | 248044));
        if let Some(i) = stop {
            tokens.truncate(i);
        }
        println!(
            "{}",
            json!({"name":case["name"],"kind":case["kind"],"prompt":ids.len(),"tokens":tokens,
            "processed":processed,"stop":stop,"wall_s":wall,"token_times_s":times,"spec":stats,"inspection":trace,
            "capacity":capacity,"request_pool_bytes":pool_sample(&e),
            "free_bytes":e.ctx().mem_get_info()?.0})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{best_rate_len, prefix_len};

    #[test]
    fn rate_gate_trades_expected_prefix_against_incremental_cost() {
        assert_eq!(best_rate_len(&[0.1], 4.5), 1);
        assert_eq!(best_rate_len(&[0.01, 0.01, 1.0], 4.5), 2);
        assert_eq!(best_rate_len(&[0.95, 0.9, 0.8, 0.01], 4.5), 3);
        assert_eq!(best_rate_len(&[1.0; 8], 4.5), 8);
        assert_eq!(best_rate_len(&[1.0; 8], 1.0), 2);
    }

    #[test]
    fn prefix_gate_accounts_for_earlier_slots_and_keeps_equality() {
        let q = [0.5, 0.5, 0.5, 1.0];
        assert_eq!(prefix_len(&q, 0.25), 2);
        assert_eq!(prefix_len(&q, 0.6), 1);
        assert_eq!(prefix_len(&q, 0.0), 4);
        assert_eq!(prefix_len(&[0.01], 1.0), 1);
    }
}
