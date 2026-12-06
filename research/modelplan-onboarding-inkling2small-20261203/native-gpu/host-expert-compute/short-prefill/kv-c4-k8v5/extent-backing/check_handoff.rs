use memra_gguf::safetensors::StModel;
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, BufRead, Write};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

fn digest(model: &StModel, experts: &str, disk: &fs::Metadata) -> Result<String, String> {
    let mut hash = Sha256::new();
    for pair in experts.lines() {
        let (layer, expert) = pair.split_once(' ').ok_or("invalid expert pair")?;
        for projection in ["w1", "w3", "w2"] {
            for field in ["trellis", "suh", "svh", "mul1"] {
                let name = format!("model.llm.layers.{layer}.mlp.experts.{expert}.{projection}.{field}");
                let (_, file, _, _) = model.raw_extent(&name).ok_or("missing tensor extent")?;
                let info = file.metadata().map_err(|e| e.to_string())?;
                if (info.dev(), info.ino()) != (disk.dev(), disk.ino()) {
                    return Err(format!("tensor was not bound to the backing file: {name}"));
                }
                let (_, bytes) = model.raw(&name).ok_or("missing tensor bytes")?;
                hash.update(bytes);
            }
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    let base = Path::new(&args[1]);
    let overlay = Path::new(&args[2]);
    let ids = fs::read_to_string(&args[3]).map_err(|e| e.to_string())?;
    let disk = fs::metadata(overlay.join("experts.safetensors")).map_err(|e| e.to_string())?;
    let model = StModel::open_with_exl3_expert_overlay(base, Some(overlay))?;
    println!("{}", digest(&model, &ids, &disk)?);
    io::stdout().flush().map_err(|e| e.to_string())?;
    let mut line = String::new();
    io::stdin().lock().read_line(&mut line).map_err(|e| e.to_string())?;
    if line.trim_end() != "host-ready" {
        return Err("host handoff did not complete".into());
    }
    println!("{}", digest(&model, &ids, &disk)?);
    Ok(())
}
