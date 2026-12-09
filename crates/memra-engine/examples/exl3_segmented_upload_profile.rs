//! Time the same published expert bytes in one device slab, using separate or adjacent source ranges.
use cudarc::driver::{CudaContext, sys::CUevent_flags};
use memmap2::MmapOptions;
use serde_json::{Value, json};
use std::{fs::File, path::PathBuf, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let mut plan: Value =
        serde_json::from_reader(File::open(args.next().ok_or("missing source plan")?)?)?;
    let file = File::open(args.next().ok_or("missing source bytes")?)?;
    let source = unsafe { MmapOptions::new().map(&file)? };
    if args.next().is_some() || Some(source.len() as u64) != plan["payload_bytes"].as_u64() {
        return Err("invalid source size or arguments".into());
    }
    let separate: Vec<[usize; 3]> = serde_json::from_value(plan["separate"].take())?;
    let segmented: Vec<[usize; 3]> = serde_json::from_value(plan["segmented"].take())?;
    let layouts = [&separate, &segmented];
    let mut expected = vec![0u8; source.len()];
    for (arm, list) in layouts.iter().enumerate() {
        let mut end = 0;
        for &[src, dst, n] in list.iter() {
            if dst != end || n == 0 {
                return Err("device plan contains a hole or overlap".into());
            }
            end = dst.checked_add(n).ok_or("target overflow")?;
            let data = source
                .get(src..src.checked_add(n).ok_or("source overflow")?)
                .ok_or("source range")?;
            let output = expected.get_mut(dst..end).ok_or("target range")?;
            if arm == 0 {
                output.copy_from_slice(data);
            } else if output != data {
                return Err("transfer arms name different expert bytes".into());
            }
        }
        if end != expected.len() {
            return Err("incomplete destination".into());
        }
    }
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let mut slab = stream.alloc_zeros::<u8>(source.len())?;
    let first = ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
    let last = ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
    for trial in 0..28 {
        for i in 0..2 {
            let arm = (trial + i) % 2;
            if trial == 0 {
                stream.memset_zeros(&mut slab)?;
            }
            stream.synchronize()?;
            let start = Instant::now();
            first.record(&stream)?;
            for &[src, dst, count] in layouts[arm] {
                let mut target = slab.try_slice_mut(dst..dst + count).ok_or("device range")?;
                stream.memcpy_htod(&source[src..src + count], &mut target)?;
            }
            last.record(&stream)?;
            last.synchronize()?;
            let wall_ms = start.elapsed().as_secs_f64() * 1000.;
            let event_ms = first.elapsed_ms(&last)?;
            if trial == 0 && stream.clone_dtoh(&slab)? != expected {
                return Err("GPU transfer readback differs from the canonical plane bytes".into());
            }
            if trial >= 4 {
                println!(
                    "{}",
                    json!({"pair":trial-4,"arm":arm,"calls":layouts[arm].len(),
                    "bytes":source.len(),"event_ms":event_ms,"wall_ms":wall_ms})
                );
            }
        }
    }
    Ok(())
}
