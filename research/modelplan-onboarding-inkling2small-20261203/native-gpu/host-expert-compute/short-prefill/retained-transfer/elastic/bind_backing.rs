use memra_gguf::safetensors::StModel;
use std::{env, fs, os::unix::fs::MetadataExt, path::Path, sync::Arc};

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    let base = Path::new(&args[1]);
    let backing = Path::new(&args[2]);
    let model = StModel::open_with_exl3_expert_overlay(base, Some(backing))?;
    if args[3] == "--open-only" {
        return Ok(());
    }
    let ids = fs::read_to_string(&args[3]).map_err(|e| e.to_string())?;
    let expected = fs::metadata(backing.join("experts.safetensors")).map_err(|e| e.to_string())?;
    let mut payload = 0;
    let mut count = 0;
    for line in ids.lines() {
        let (layer, id) = line.split_once(' ').ok_or("invalid expert id")?;
        let p = format!("model.llm.layers.{layer}.mlp.experts.{id}");
        let mut ranges = Vec::new();
        let mut backing_arc = None;
        for proj in ["w1", "w3", "w2"] {
            for field in ["trellis", "suh", "svh", "mul1"] {
                let name = format!("{p}.{proj}.{field}");
                let (m, file, start, len) = model.raw_extent(&name).ok_or("missing extent")?;
                let stat = file.metadata().map_err(|e| e.to_string())?;
                if (stat.dev(), stat.ino()) != (expected.dev(), expected.ino()) {
                    return Err(format!("{name} still bound to sparse base"));
                }
                if let Some(prev) = &backing_arc {
                    assert!(Arc::ptr_eq(prev, &m));
                } else {
                    backing_arc = Some(m);
                }
                if field != "mul1" {
                    ranges.push((start, len));
                    payload += len;
                }
            }
        }
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            assert_eq!(pair[0].0 + pair[0].1, pair[1].0);
        }
        let projection = |part: &str| {
            let prefix = format!("{p}.{part}");
            let width = |plane: &str| model.raw(&format!("{prefix}.{plane}")).unwrap().1.len() / 2;
            model.exl3_projection(
                &prefix,
                width("suh"),
                width("svh"),
                memra_gguf::safetensors::exl3::Codebook::Mul1,
            )
        };
        let (gate, up, down) = (projection("w1")?, projection("w3")?, projection("w2")?);
        let span = model
            .exl3_expert_span(&format!("{p}.w1.trellis"), [&gate, &up, &down])
            .ok_or("native expert loader did not expose the contiguous donor")?;
        let (file, at) = span
            .backing
            .ok_or("verified shard lacks positioned-read metadata")?;
        let stat = file.metadata().map_err(|e| e.to_string())?;
        assert_eq!((stat.dev(), stat.ino()), (expected.dev(), expected.ino()));
        assert_eq!(at, ranges[0].0 as u64);
        assert_eq!(
            span.bytes.len(),
            ranges.iter().map(|&(_, n)| n).sum::<usize>()
        );
        count += 1;
    }
    println!("{count} {payload}");
    Ok(())
}
