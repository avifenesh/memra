//! Emit the native, non-resident staging-bank uploads for a fixed four-session burst.
#[allow(dead_code)]
mod decode_slots;
#[allow(dead_code)]
mod decode_visits;
#[allow(dead_code)]
mod expert_waves;
use std::{
    env, fs,
    io::{BufWriter, Write},
};

fn words(path: &str) -> Vec<u32> {
    let b = fs::read(path).unwrap();
    assert_eq!(b.len() % 4, 0);
    b.chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let route = words(&args[1]);
    let capacity = words(&args[2]);
    let sizes = words(&args[3]);
    let bank = args[4].parse::<usize>().unwrap();
    assert_eq!(
        (route.len(), capacity.len(), sizes.len()),
        (63 * 48 * 32, 48, 48 * 384)
    );
    let mut state: Vec<_> = capacity
        .iter()
        .map(|&c| {
            (
                decode_slots::Slots::new(c as usize),
                decode_visits::VisitRetention::default(),
            )
        })
        .collect();
    let mut out = BufWriter::new(fs::File::create(&args[5]).unwrap());
    for (step, grant) in route.chunks_exact(48 * 32).enumerate() {
        let sessions: Vec<_> = (0..4).map(|s| (s, step as u64 + 100 * s as u64)).collect();
        for (layer, routed) in grant.chunks_exact(32).enumerate() {
            let cost: Vec<_> = sizes[layer * 384..(layer + 1) * 384]
                .iter()
                .map(|&v| v as usize)
                .collect();
            let (slots, visits) = &mut state[layer];
            let mut fill = 0;
            let (kept, _) = visits
                .retain(slots, &sessions, routed, 8, &cost, |id, _| {
                    fill += cost[id as usize];
                    Ok(())
                })
                .unwrap();
            let mut missing = cost.clone();
            for (id, _) in kept {
                missing[id as usize] = 0;
            }
            let (waves, _) = expert_waves::plan_uploads(routed, &missing, bank, true).unwrap();
            writeln!(out, "F {step} {layer} {fill}").unwrap();
            for wave in waves.into_iter().filter(|w| !w.uploads.is_empty()) {
                write!(out, "W {step} {layer}").unwrap();
                for (id, _) in wave.uploads {
                    write!(out, " {id}").unwrap();
                }
                writeln!(out).unwrap();
            }
        }
    }
}
