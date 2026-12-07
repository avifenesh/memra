//! Replay temporarily lending same-layout resident expert allocations to the native decode cache.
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

const LAYERS: usize = 48;
const EXPERTS: usize = 384;
const RANKS: usize = 32;
const GRANTS: usize = 63;
const CASES: usize = 33;

fn words(path: &str) -> Vec<u32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}

struct Layer {
    slots: Slots,
    visits: VisitRetention,
    sizes: Vec<usize>,
    base_slots: usize,
    // Physical ownership for each loan. A backup becomes necessary on first overwrite.
    loans: Vec<(u32, u32, bool)>,
}

impl Layer {
    fn lend(&mut self, selected: &[u32], payload: &[u32]) {
        assert!(self.loans.is_empty());
        self.slots.resize(self.base_slots + selected.len());
        for (i, &id) in selected.iter().enumerate() {
            assert_eq!(self.sizes[id as usize], 0);
            self.sizes[id as usize] = payload[id as usize] as usize;
            assert!(self.sizes[id as usize] > 0);
            self.slots.publish(self.base_slots + i, id);
            self.loans.push((id, id, false));
        }
    }

    fn grant(&mut self, routed: &[u32], step: usize) -> [u64; 6] {
        let sessions = [
            (0, step as u64),
            (1, 100 + step as u64),
            (2, 200 + step as u64),
            (3, 300 + step as u64),
        ];
        let mut unique = [false; EXPERTS];
        let mut missed = 0u64;
        let mut donor_misses = 0u64;
        for &id in routed {
            let e = id as usize;
            if self.sizes[e] != 0
                && !std::mem::replace(&mut unique[e], true)
                && !self.slots.contains(id)
            {
                missed += self.sizes[e] as u64;
                if self.loans.iter().any(|loan| loan.0 == id) {
                    donor_misses += self.sizes[e] as u64;
                }
            }
        }
        let mut backup = 0u64;
        let mut fills = 0u64;
        self.visits
            .retain(
                &mut self.slots,
                &sessions,
                routed,
                8,
                &self.sizes,
                |id, slot| {
                    fills += self.sizes[id as usize] as u64;
                    if slot >= self.base_slots {
                        let (original, owner, saved) = &mut self.loans[slot - self.base_slots];
                        assert_ne!(*owner, id);
                        if !*saved {
                            assert_eq!(*original, *owner);
                            backup += self.sizes[*original as usize] as u64;
                            *saved = true;
                        }
                        *owner = id;
                    }
                    Ok(())
                },
            )
            .unwrap();
        let mut restore = 0u64;
        let mut held = 0u64;
        for &(original, owner, saved) in &self.loans {
            assert!(self.slots.contains(owner));
            if saved {
                held += self.sizes[original as usize] as u64;
            }
            if original != owner {
                assert!(saved);
                restore += self.sizes[original as usize] as u64;
            }
        }
        assert!(fills <= missed && donor_misses <= missed && restore <= held);
        [missed, fills, backup, restore, held, donor_misses]
    }
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let routes = words(&args[1]);
    let host = words(&args[2]);
    let physical = words(&args[3]);
    let caps = words(&args[4]);
    let selected = fs::read(&args[5]).unwrap();
    let start = args[6].parse::<usize>().unwrap();
    let mut out = BufWriter::new(fs::File::create(&args[7]).unwrap());
    assert_eq!(caps.len(), LAYERS);
    assert_eq!(host.len(), LAYERS * EXPERTS);
    assert_eq!(physical.len(), host.len());
    assert_eq!(routes.len(), CASES * GRANTS * LAYERS * RANKS);
    assert_eq!(selected.len(), CASES * LAYERS * EXPERTS);
    for case in 0..CASES {
        let mut layers: Vec<_> = caps
            .iter()
            .enumerate()
            .map(|(l, &cap)| Layer {
                slots: Slots::new(cap as usize),
                visits: VisitRetention::default(),
                sizes: host[l * EXPERTS..(l + 1) * EXPERTS]
                    .iter()
                    .map(|&n| n as usize)
                    .collect(),
                base_slots: cap as usize,
                loans: Vec::new(),
            })
            .collect();
        for step in 0..GRANTS {
            let mut totals = [0u64; 6];
            for (l, layer) in layers.iter_mut().enumerate() {
                if step == start {
                    let s = (case * LAYERS + l) * EXPERTS;
                    let ids: Vec<_> = selected[s..s + EXPERTS]
                        .iter()
                        .enumerate()
                        .filter_map(|(id, &flag)| (flag != 0).then_some(id as u32))
                        .collect();
                    layer.lend(&ids, &physical[l * EXPERTS..(l + 1) * EXPERTS]);
                }
                let offset = ((case * GRANTS + step) * LAYERS + l) * RANKS;
                for (total, value) in totals
                    .iter_mut()
                    .zip(layer.grant(&routes[offset..offset + RANKS], step))
                {
                    *total += value;
                }
            }
            for value in totals {
                out.write_all(&value.to_le_bytes()).unwrap();
            }
        }
    }
    out.flush().unwrap();
}
