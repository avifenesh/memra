//! Count exact routed expert uploads and first source touches through Memra's native slot policies.
#[allow(dead_code)]
#[path = "../c1-q8-expert-residency/native/decode_slots.rs"]
mod decode_slots;
#[allow(dead_code)]
#[path = "../c1-q8-expert-residency/native/decode_visits.rs"]
mod decode_visits;

use decode_slots::{Lookup, Slots};
use decode_visits::{VisitRetention, VisitScoring};
use std::fs;
use std::io::{BufWriter, Write};

const LAYERS: usize = 48;
const EXPERTS: usize = 384;
const TOP: usize = 8;
const GRANTS: usize = 63;

struct LayerState {
    slots: Slots,
    votes: VisitRetention,
    touched_source: [bool; EXPERTS],
}

impl LayerState {
    fn new(capacity: usize) -> Self {
        let mut votes = VisitRetention::default();
        votes.set_scoring(VisitScoring::Decayed);
        Self {
            slots: Slots::new(capacity),
            votes,
            touched_source: [false; EXPERTS],
        }
    }

    fn count(
        &mut self,
        ids: &[u32],
        sessions: &[(usize, u64)],
        sizes: &[usize],
        backing: &[u8],
        totals: &mut [u64; 6],
    ) {
        for (idx, &id) in ids.iter().enumerate() {
            let expert = id as usize;
            let size = sizes[expert] as u64;
            if size == 0 || ids[..idx].contains(&id) || self.slots.contains(id) {
                continue;
            }
            totals[0] += size;
            let source = backing[expert];
            if source != 0 {
                assert!(source <= 2);
                totals[1 + source as usize] += size;
                if !self.touched_source[expert] {
                    totals[3 + source as usize] += size;
                }
                self.touched_source[expert] = true;
            }
        }
        if sessions.len() == 1 {
            for &id in ids {
                if sizes[id as usize] == 0 {
                    continue;
                }
                if let Lookup::Fill(slot) = self.slots.lookup(id, ids) {
                    totals[1] += sizes[id as usize] as u64;
                    self.slots.publish(slot, id);
                }
            }
        } else {
            self.votes
                .retain(&mut self.slots, sessions, ids, TOP, sizes, |id, _| {
                    totals[1] += sizes[id as usize] as u64;
                    Ok(())
                })
                .unwrap();
        }
    }
}

fn words(path: &str) -> Vec<usize> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
        .collect()
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let width: usize = args[1].parse().unwrap();
    assert!(width == 1 || width == 4);
    let sizes = words(&args[2]);
    let caps = words(&args[3]);
    let backing = fs::read(&args[4]).unwrap();
    let raw = fs::read(&args[5]).unwrap();
    let stride = TOP * width;
    assert_eq!(raw.len() % (2 * stride * GRANTS * LAYERS), 0);
    let routes: Vec<u32> = raw
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes(b.try_into().unwrap()) as u32)
        .collect();
    assert_eq!(caps.len(), LAYERS);
    assert_eq!(sizes.len(), LAYERS * EXPERTS);
    assert_eq!(backing.len(), sizes.len());
    let prompts = fs::read(&args[6]).unwrap();
    let cohorts = routes.chunks_exact(GRANTS * LAYERS * stride);
    assert_eq!(prompts.len(), cohorts.len() * LAYERS * EXPERTS);
    let mut out = BufWriter::new(fs::File::create(&args[7]).unwrap());
    for (cohort, prompt) in cohorts.zip(prompts.chunks_exact(LAYERS * EXPERTS)) {
        let mut layers: Vec<_> = caps.iter().copied().map(LayerState::new).collect();
        for (state, seen) in layers.iter_mut().zip(prompt.chunks_exact(EXPERTS)) {
            for (touched, &on) in state.touched_source.iter_mut().zip(seen) {
                *touched = on != 0;
            }
        }
        for (step, grant) in cohort.chunks_exact(LAYERS * stride).enumerate() {
            let sessions: Vec<_> = (0..width)
                .map(|i| (i, step as u64 + 100 * i as u64))
                .collect();
            for (layer, ids) in grant.chunks_exact(stride).enumerate() {
                let start = layer * EXPERTS;
                let mut totals = [0; 6];
                layers[layer].count(
                    ids,
                    &sessions,
                    &sizes[start..start + EXPERTS],
                    &backing[start..start + EXPERTS],
                    &mut totals,
                );
                assert!(totals[1] <= totals[0] && totals[2] + totals[3] <= totals[0]);
                for v in totals {
                    out.write_all(&v.to_le_bytes()).unwrap();
                }
            }
        }
    }
    out.flush().unwrap();
}
