//! The native checkpoint runner for `memra model verify checkpoint --against qwen4_moe
//! --native-runner <this binary>` on the serving route: memra-server's qwen4_moe route brought
//! up as the server brings it up (configuration, seams, residency, warm-up), the probe prefilled
//! with the route's own prefill schedule, and the last row's logits written as a
//! `memra-checkpoint-oracle-v1` tape.
//!
//! usage: qwen4-moe-route-checkpoint CKPT_DIR TOKEN...
//!   MEMRA_ORACLE_OUT=FILE  required: where the tape goes
//!   MEMRA_Q4E_SEAMS        the route's seams; the runner refuses a program in no declared class
//!   MEMRA_Q4E_EXPERTS, MEMRA_Q4E_PREFILL_CHUNK, MEMRA_Q4E_PROMOTE_RESERVE_MIB  as for the route

use memra_server::qwen4_moe_checkpoint::checkpoint_logits;
use std::path::PathBuf;
use std::sync::Arc;

fn main() {
    if let Err(e) = run() {
        eprintln!("qwen4-moe-route-checkpoint: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .ok_or("usage: qwen4-moe-route-checkpoint CKPT_DIR TOKEN...")?,
    );
    let tokens = args
        .map(|a| a.parse::<u32>().map_err(|e| format!("token {a:?}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let out = std::env::var("MEMRA_ORACLE_OUT").map_err(|_| "MEMRA_ORACLE_OUT is required")?;
    let tok =
        memra_tokenizer::Tokenizer::from_hf_dir(&dir).map_err(|e| format!("tokenizer: {e}"))?;
    let (class, logits) = checkpoint_logits(&dir, Arc::new(tok), &tokens)?;
    let mut text = format!(
        "format\tmemra-checkpoint-oracle-v1\nengine\tmemra-qwen4-moe-route\nnumeric_class\t{class}\ntokens\t{}\nvocab\t{}\n",
        tokens
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","),
        logits.len()
    );
    for (i, v) in logits.iter().enumerate() {
        text.push_str(&format!("logit\t{i}\t{:08x}\n", v.to_bits()));
    }
    std::fs::write(&out, text).map_err(|e| format!("{out}: {e}"))?;
    let argmax = logits
        .iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |b, (i, &v)| if v > b.1 { (i, v) } else { b },
        )
        .0;
    eprintln!(
        "qwen4-moe-route-checkpoint: class {class}, argmax {argmax}, {} logits",
        logits.len()
    );
    Ok(())
}
