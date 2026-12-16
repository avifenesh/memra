//! Compare the native Tether v4 drafter with tools/tether_oracle.py.
use memra_engine::{
    Engine,
    qwen4exp_gpu::{self as q, LoadOptions, Qwen4ExpGpu, Tether},
};
use std::path::PathBuf;

// Hold capacity and prefill geometry constant. The caller can compare these
// live allocation deltas to its memory model without counting cached pool pages.
fn rollback(e: &Engine, m: &Qwen4ExpGpu) -> Result<(), Box<dyn std::error::Error>> {
    let used = || -> Result<usize, Box<dyn std::error::Error>> {
        e.stream().synchronize()?;
        let (_, bytes) = e.pool_reserved_used();
        if bytes == 0 {
            return Err("CUDA pool usage unavailable".into());
        }
        Ok(bytes)
    };
    for width in 2..=9 {
        let mut state = m.alloc_state_reserve(e, 1100, 128, None)?;
        let before = used()?;
        m.spec_arm_ring(e, &mut state, width, 256)?;
        let after = used()?;
        if after <= before {
            return Err("no live allocation for rollback".into());
        }
        println!(
            "{}",
            serde_json::json!({"width":width, "capacity":1100, "ring":256,
            "before":before, "after":after, "rollback_bytes":after-before})
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    q::apply_env_seams();
    let e = Engine::new(0)?;
    let load = |target: &PathBuf| -> Result<Qwen4ExpGpu, Box<dyn std::error::Error>> {
        let vocab = memra_tokenizer::Tokenizer::from_hf_dir(target)?.vocab_size();
        Qwen4ExpGpu::load_from_dir_with(
            &e,
            target,
            LoadOptions {
                exl3_trunk_bf16: true,
                diet_at_load: true,
                ngram_mapped: true,
                load_mtp: false,
                ..Default::default()
            },
        )?
        .for_generation(&e, vocab)
    };
    match args.as_slice() {
        [flag, target] if flag.as_os_str() == "--rollback" => return rollback(&e, &load(target)?),
        [dir, oracle] => Tether::load(&e, dir)?.parity(&e, oracle)?,
        [dir, flag, target, out] if flag.as_os_str() == "--capture" => {
            return Tether::load(&e, dir)?.capture_rewind(&e, &load(target)?, out);
        }
        _ => return Err("usage: tether_parity DRAFT (ORACLE | --capture TARGET OUT) or tether_parity --rollback TARGET".into()),
    }
    println!("tether_parity: ALL PASS");
    Ok(())
}
