//! Compare the native Tether v4 drafter with tools/tether_oracle.py.
use memra_engine::{
    Engine,
    qwen4exp_gpu::{self as q, LoadOptions, Qwen4ExpGpu, Tether},
};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    q::apply_env_seams();
    let e = Engine::new(0)?;
    match args.as_slice() {
        [dir, oracle] => Tether::load(&e, dir)?.parity(&e, oracle)?,
        [dir, flag, target, out] if flag.as_os_str() == "--capture" => {
            let vocab = memra_tokenizer::Tokenizer::from_hf_dir(target)?.vocab_size();
            let m = Qwen4ExpGpu::load_from_dir_with(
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
            .for_generation(&e, vocab)?;
            return Tether::load(&e, dir)?.capture_rewind(&e, &m, out);
        }
        _ => return Err("usage: tether_parity DRAFT (ORACLE | --capture TARGET OUT)".into()),
    }
    println!("tether_parity: ALL PASS");
    Ok(())
}
