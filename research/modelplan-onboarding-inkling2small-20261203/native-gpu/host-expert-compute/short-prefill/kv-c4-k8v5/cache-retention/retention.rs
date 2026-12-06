//! Replay one uninterrupted four-session burst on the published Memra slot implementation.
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

fn read_words(path: &str) -> Vec<u32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}

struct ReplayLayer {
    slots: Slots,
    visits: VisitRetention,
}

impl ReplayLayer {
    fn new(capacity: usize, scoring: decode_visits::VisitScoring) -> Self {
        let mut visits = VisitRetention::default();
        visits.set_scoring(scoring);
        Self {
            slots: Slots::new(capacity),
            visits,
        }
    }

    fn run(&mut self, step: usize, routed: &[u32], sizes: &[usize]) -> [u64; 2] {
        let sessions = [
            (0, step as u64),
            (1, step as u64 + 100),
            (2, step as u64 + 200),
            (3, step as u64 + 300),
        ];
        let mut uploads = 0;
        let mut seen = [false; 384];
        for &id in routed {
            let i = id as usize;
            if !std::mem::replace(&mut seen[i], true) && !self.slots.contains(id) {
                uploads += sizes[i] as u64;
            }
        }
        let mut fills = 0;
        self.visits
            .retain(&mut self.slots, &sessions, routed, 8, sizes, |id, _| {
                fills += sizes[id as usize] as u64;
                Ok(())
            })
            .unwrap();
        assert!(fills <= uploads);
        [uploads, fills]
    }
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let routes = read_words(&args[1]);
    let layout = read_words(&args[2]);
    let slots = read_words(&args[3]);
    let mut output = BufWriter::new(fs::File::create(&args[4]).unwrap());
    assert_eq!(slots.len(), 48);
    assert_eq!(layout.len(), 48 * 384);
    assert_eq!(routes.len() % (63 * 48 * 32), 0);
    let sizes: Vec<_> = layout.into_iter().map(|s| s as usize).collect();
    for trial in routes.chunks_exact(63 * 48 * 32) {
        let build = |scoring| {
            slots
                .iter()
                .map(|&n| ReplayLayer::new(n as usize, scoring))
                .collect::<Vec<_>>()
        };
        let mut incumbent = build(decode_visits::VisitScoring::FourGrants);
        let mut candidate = build(decode_visits::VisitScoring::Decayed);
        for (step, grant) in trial.chunks_exact(48 * 32).enumerate() {
            for (layer, row) in grant.chunks_exact(32).enumerate() {
                let cost = &sizes[layer * 384..(layer + 1) * 384];
                for bytes in incumbent[layer]
                    .run(step, row, cost)
                    .into_iter()
                    .chain(candidate[layer].run(step, row, cost))
                {
                    output.write_all(&bytes.to_le_bytes()).unwrap();
                }
            }
        }
    }
    output.flush().unwrap();
}
