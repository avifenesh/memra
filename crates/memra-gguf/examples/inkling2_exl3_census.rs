//! Read-only verification of an entire Inkling 2 Small text EXL3 image against the source geometry.
//! Pass the candidate directory, the canonical source directory and optionally a per-expert byte table output.
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use memra_gguf::model_packs::inkling2::exl3::Exl3TextWeights;
use memra_gguf::safetensors::StModel;
use memra_gguf::safetensors::exl3::Exl3Projection;
use serde_json::json;

fn bytes(p: &Exl3Projection<'_>) -> usize {
    p.trellis.len() + p.input_scales.len() + p.output_scales.len()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = PathBuf::from(args.next().ok_or("expected an EXL3 directory")?);
    let source = PathBuf::from(
        args.next()
            .ok_or("expected the canonical source checkpoint directory")?,
    );
    let overlay = std::env::var_os("MEMRA_INKLING_EXL3_EXPERT_OVERLAY").map(PathBuf::from);
    let model = StModel::open_with_exl3_expert_overlay(&path, overlay.as_deref())?;
    let (config, text) = Exl3TextWeights::from_export(
        &model,
        &fs::read_to_string(path.join("config.json"))?,
        &fs::read_to_string(source.join("config.json"))?,
        &fs::read_to_string(source.join("hf_quant_config.json"))?,
    )?;
    let mut sizes = args
        .next()
        .map(|path| fs::File::create(path).map(BufWriter::new))
        .transpose()?;
    if args.next().is_some() {
        return Err("expected at most one expert byte table output".into());
    }
    if let Some(out) = sizes.as_mut() {
        writeln!(out, "layer\texpert\tgate_bits\tup_bits\tdown_bits\tbytes")?;
    }
    let mut expert_rates = BTreeMap::new();
    let mut expert_bytes = 0;
    let mut upload_spans = 0;
    let mut upload_span_bytes = 0;
    let mut run_counts = BTreeMap::new();
    let mut segmented_bytes = 0usize;
    for (layer_id, layer) in text.experts.iter().enumerate() {
        for (expert_id, e) in layer.iter().enumerate() {
            if let Some(span) = e.upload_span {
                upload_spans += 1;
                upload_span_bytes += span.bytes.len();
            }
            if let Some(runs) = &e.upload_runs {
                *run_counts.entry(runs.ranges.len()).or_insert(0usize) += 1;
                let total: usize = runs.ranges.iter().map(|s| s.len()).sum();
                if total != bytes(&e.gate) + bytes(&e.up) + bytes(&e.down) {
                    return Err("segmented expert payload size differs".into());
                }
                for (i, p) in [&e.gate, &e.up, &e.down].iter().enumerate() {
                    for (j, field) in [p.trellis, p.input_scales, p.output_scales]
                        .iter()
                        .enumerate()
                    {
                        let mut offset = runs.offsets[i][j];
                        let mut source = None;
                        for range in &runs.ranges {
                            if offset < range.len() {
                                source = range.get(offset..offset + field.len());
                                break;
                            }
                            offset -= range.len();
                        }
                        if source.map(|s| s.as_ptr()) != Some(field.as_ptr()) {
                            return Err(
                                "segmented descriptor points to a different source plane".into()
                            );
                        }
                    }
                }
                segmented_bytes += total;
            }
            if let Some(out) = sizes.as_mut() {
                writeln!(
                    out,
                    "{layer_id}\t{expert_id}\t{}\t{}\t{}\t{}",
                    e.gate.bits,
                    e.up.bits,
                    e.down.bits,
                    bytes(&e.gate) + bytes(&e.up) + bytes(&e.down)
                )?;
            }

            for p in [&e.gate, &e.up, &e.down] {
                *expert_rates.entry(p.bits).or_insert(0usize) += 1;
                expert_bytes += bytes(p);
            }
        }
    }
    if let Some(out) = sizes.as_mut() {
        out.flush()?;
    }
    let mut dense_rates = BTreeMap::new();
    for p in text.projections.values() {
        *dense_rates.entry(p.bits).or_insert(0usize) += 1;
    }
    let head_name = "model.llm.unembed.weight";
    let (head_logical, head_stored) = if let Some(head) = text.projections.get(head_name) {
        (head.outputs, head.output_scales.len() / 2)
    } else {
        let (info, _) = text.plain.get(head_name).ok_or("missing output head")?;
        let rows = usize::try_from(info.shape[0])?;
        (rows, rows)
    };
    let mut plain_types = BTreeMap::new();
    for (info, _) in text.plain.values() {
        *plain_types.entry(&info.dtype).or_insert(0usize) += 1;
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "layers": text.experts.len(),
            "expert_codebook": text.expert_codebook_label(),
            "expert_bank_codebooks": text.bank_codebooks.iter().map(|c| c.marker().0).collect::<Vec<_>>(),
            "log_scaling_n_floor": config.inkling2.as_ref().ok_or("missing text geometry")?.log_scaling_n_floor,
            "experts": text.experts.iter().map(Vec::len).sum::<usize>(),
            "expert_projection_rates": expert_rates,
            "expert_bytes": expert_bytes,
            "single_upload_experts": upload_spans,
            "single_upload_bytes": upload_span_bytes,
            "segmented_upload_run_counts": run_counts,
            "segmented_upload_payload_bytes": segmented_bytes,
            "dense_projection_rates": dense_rates,
            "dense_projection_bytes": text.projections.values().map(bytes).sum::<usize>(),
            "plain_count_by_dtype": plain_types,
            "plain_bytes": text.plain.values().map(|(_,b)|b.len()).sum::<usize>(),
            "indexed_planes": model.names().count(),
            "output_head_logical": head_logical,
            "output_head_stored": head_stored,
        }))?
    );
    Ok(())
}
