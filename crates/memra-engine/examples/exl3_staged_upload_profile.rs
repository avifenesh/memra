//! Paired copy profile for eight real EXL3 experts. Both arms use the same
//! pageable host mapping, device slab, bytes, stream and destination offsets.
use cudarc::driver::{CudaContext, sys::CUevent_flags};
use memmap2::MmapOptions;
use serde_json::{Value, json};
use std::{fs::File, path::PathBuf, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("expected sample directory")?,
    );
    let mut sample: Value = serde_json::from_reader(File::open(directory.join("sample.json"))?)?;
    let field_bytes: Vec<[usize; 9]> = serde_json::from_value(sample["field_bytes"].take())?;
    let file = File::open(directory.join("weights.bin"))?;
    // The package verifies the immutable input digest before launching the profiler.
    let src = unsafe { MmapOptions::new().map(&file)? };
    let mut individual = Vec::new();
    let mut packed = Vec::new();
    let mut offset = 0usize;
    for expert in field_bytes {
        let start = offset;
        for size in expert {
            if size == 0 {
                return Err("empty expert plane".into());
            }
            let end = offset.checked_add(size).ok_or("expert span overflow")?;
            individual.push(offset..end);
            offset = end;
        }
        packed.push(start..offset);
    }
    if packed.len() != 8 || offset != src.len() {
        return Err("inconsistent eight-expert package".into());
    }
    for byte in src.iter().step_by(4096) {
        std::hint::black_box(*byte);
    }
    let context = CudaContext::new(0)?;
    let stream = context.default_stream();
    let mut slab = stream.alloc_zeros::<u8>(src.len())?;
    let first = context.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
    let last = context.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
    for trial in 0..28 {
        for arm in 0..2 {
            let whole = (trial + arm) % 2 == 1;
            let spans = if whole { &packed } else { &individual };
            stream.synchronize()?;
            let start = Instant::now();
            first.record(&stream)?;
            for range in spans {
                let mut dest = slab
                    .try_slice_mut(range.clone())
                    .ok_or("invalid device span")?;
                stream.memcpy_htod(&src[range.clone()], &mut dest)?;
            }
            last.record(&stream)?;
            last.synchronize()?;
            let wall_ms = start.elapsed().as_secs_f64() * 1_000.0;
            let event_ms = first.elapsed_ms(&last)?;
            if trial == 0 && stream.clone_dtoh(&slab)?.as_slice() != &src[..] {
                return Err("CUDA readback differs from source".into());
            }
            if trial >= 4 {
                println!(
                    "{}",
                    json!({"trial":trial,"packed":whole,"copies":spans.len(),
                    "bytes":src.len(),"event_ms":event_ms,"wall_ms":wall_ms})
                );
            }
        }
    }
    Ok(())
}
