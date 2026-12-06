//! Count actual cold expert misses and permanent expert demand for four simultaneous users.
#[allow(dead_code)]
mod decode_slots;
#[allow(dead_code)]
mod decode_visits;

use decode_slots::Slots;
use decode_visits::VisitRetention;
use std::{
    env, fs,
    io::{BufWriter, Write},
};

fn words(path: &str) -> Vec<u32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    let routes = words(&args[0]);
    let sizes: Vec<usize> = words(&args[1]).into_iter().map(|n| n as usize).collect();
    let caps = words(&args[2]);
    let mut scores = BufWriter::new(fs::File::create(&args[3]).unwrap());
    let mut cost = BufWriter::new(fs::File::create(&args[4]).unwrap());
    let mut late = BufWriter::new(fs::File::create(&args[5]).unwrap());
    assert_eq!(
        (sizes.len(), caps.len(), routes.len() % (63 * 48 * 32)),
        (48 * 384, 48, 0)
    );
    for burst in routes.chunks_exact(63 * 48 * 32) {
        let mut state: Vec<_> = caps
            .iter()
            .map(|&c| (Slots::new(c as usize), VisitRetention::default()))
            .collect();
        let mut events = vec![0u8; 48 * 384];
        let mut late_events = vec![0u8; 48 * 384];
        for (step, grant) in burst.chunks_exact(48 * 32).enumerate() {
            let sessions = [
                (0, step as u64),
                (1, step as u64 + 100),
                (2, step as u64 + 200),
                (3, step as u64 + 300),
            ];
            let mut uploaded = 0u64;
            let mut retained = 0u64;
            for (layer, routed) in grant.chunks_exact(32).enumerate() {
                let (slots, visits) = &mut state[layer];
                let offset = layer * 384;
                let bytes = &sizes[offset..offset + 384];
                let mut seen = [false; 384];
                for &id in routed {
                    let expert = id as usize;
                    if !std::mem::replace(&mut seen[expert], true) && !slots.contains(id) {
                        events[offset + expert] += 1;
                        if step >= 33 {
                            late_events[offset + expert] += 1;
                        }
                        uploaded += bytes[expert] as u64;
                    }
                }
                visits
                    .retain(slots, &sessions, routed, 8, bytes, |id, _| {
                        retained += bytes[id as usize] as u64;
                        Ok(())
                    })
                    .unwrap();
            }
            assert!(retained <= uploaded);
            cost.write_all(&uploaded.to_le_bytes()).unwrap();
            cost.write_all(&retained.to_le_bytes()).unwrap();
        }
        scores.write_all(&events).unwrap();
        late.write_all(&late_events).unwrap();
    }
    scores.flush().unwrap();
    cost.flush().unwrap();
    late.flush().unwrap();
}
