//! Classify current picks while running the serving executable's own slot transitions.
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
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .collect()
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let routes = words(&args[1]);
    let sizes: Vec<_> = words(&args[2]).into_iter().map(|n| n as usize).collect();
    let caps = words(&args[3]);
    assert_eq!(sizes.len(), 48 * 384);
    assert_eq!(caps.len(), 48);
    assert_eq!(routes.len() % (63 * 48 * 32), 0);
    let mut out = BufWriter::new(fs::File::create(&args[4]).unwrap());
    for window in routes.chunks_exact(63 * 48 * 32) {
        let mut cache: Vec<_> = caps
            .iter()
            .map(|&n| (Slots::new(n as usize), VisitRetention::default()))
            .collect();
        #[cfg(decayed)]
        for (_, policy) in &mut cache {
            policy.set_scoring(decode_visits::VisitScoring::Decayed);
        }
        for (step, grant) in window.chunks_exact(48 * 32).enumerate() {
            let sessions = [
                (0, step as u64),
                (1, step as u64 + 100),
                (2, step as u64 + 200),
                (3, step as u64 + 300),
            ];
            for (layer, picks) in grant.chunks_exact(32).enumerate() {
                let (slots, visits) = &mut cache[layer];
                let prices = &sizes[layer * 384..(layer + 1) * 384];
                let mut state = [0u8; 384];
                for &id in picks {
                    state[id as usize] = if prices[id as usize] == 0 {
                        0
                    } else if slots.contains(id) {
                        1
                    } else {
                        3
                    };
                }
                visits
                    .retain(slots, &sessions, picks, 8, prices, |id, _| {
                        assert_eq!(state[id as usize], 3);
                        state[id as usize] = 2;
                        Ok(())
                    })
                    .unwrap();
                for &id in picks {
                    out.write_all(&[state[id as usize]]).unwrap();
                }
            }
        }
    }
    out.flush().unwrap();
}
