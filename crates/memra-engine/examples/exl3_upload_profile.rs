//! Cold-upload microbenchmark on real EXL3 experts from one checkpoint shard.
//! Memra's ordinary CUDA allocation/copy path, eight misses per round, pre-touched host pages.
use memra_engine::inkling2_gpu::Dev;
use memra_gguf::safetensors::{
    StModel,
    exl3::{Exl3ExpertSpan, Exl3Projection},
};
use serde_json::json;
use std::time::Instant;

struct Expert<'a> {
    planes: [Exl3Projection<'a>; 3],
    span: Exl3ExpertSpan<'a>,
}
fn fields<'a>(p: &'a Exl3Projection<'a>) -> [&'a [u8]; 3] {
    [p.trellis, p.input_scales, p.output_scales]
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("expected the first Small EXL3 shard")?;
    let weights = StModel::open(path.as_ref())?;
    let mut experts = Vec::new();
    for id in 0..32 {
        let prefix = format!("model.llm.layers.0.mlp.experts.{id}");
        let gate = weights.exl3_mcg(&format!("{prefix}.gate_proj"), 4608, 2304)?;
        let up = weights.exl3_mcg(&format!("{prefix}.up_proj"), 4608, 2304)?;
        let down = weights.exl3_mcg(&format!("{prefix}.down_proj"), 2304, 4608)?;
        let span = weights
            .exl3_expert_span(&format!("{prefix}.gate_proj.trellis"), [&gate, &up, &down])
            .ok_or("fixture expert crosses a shard or has a gap")?;
        for byte in span.bytes.iter().step_by(4096) {
            std::hint::black_box(*byte);
        }
        experts.push(Expert {
            planes: [gate, up, down],
            span,
        });
    }
    let dev = Dev::new(0)?;
    for e in &experts {
        let combined = dev.up(e.span.bytes)?;
        for (p, row) in e.planes.iter().zip(e.span.offsets) {
            for (bytes, offset) in fields(p).into_iter().zip(row) {
                let separate = dev.up(bytes)?;
                if dev.down(&combined, offset, bytes.len())? != bytes
                    || dev.down(&separate, 0, bytes.len())? != bytes
                {
                    return Err("device byte mismatch".into());
                }
            }
        }
    }
    println!(
        "{}",
        json!({"verified_experts":experts.len(),"verified_planes_per_mode":experts.len()*9,"host":"pageable mmap, pre-touched"})
    );
    for trial in 0..20 {
        for group in 0..4 {
            let bank = &experts[group * 8..(group + 1) * 8];
            for arm in 0..2 {
                let contiguous = (trial + group + arm) % 2 == 1;
                dev.sync()?;
                let mut buffers = Vec::with_capacity(if contiguous { 8 } else { 72 });
                let mut bytes = 0;
                let start = Instant::now();
                for expert in bank {
                    if contiguous {
                        bytes += expert.span.bytes.len();
                        buffers.push(dev.up(expert.span.bytes)?);
                    } else {
                        for plane in &expert.planes {
                            for field in fields(plane) {
                                bytes += field.len();
                                buffers.push(dev.up(field)?);
                            }
                        }
                    }
                }
                dev.sync()?;
                let wall = start.elapsed().as_secs_f64();
                if trial > 1 {
                    println!(
                        "{}",
                        json!({"trial":trial,"group":group,"contiguous":contiguous,"calls":buffers.len(),"bytes":bytes,"ms":wall*1000.0,"GB_s":bytes as f64/wall/1e9})
                    );
                }
                drop(buffers);
            }
        }
    }
    Ok(())
}
