//! Evaluate singleton expert residency on the same IDs through Memra's native slot planner.
#[allow(dead_code)]
#[path = "native/decode_slots.rs"]
mod decode_slots;
#[allow(dead_code)]
#[path = "native/decode_visits.rs"]
mod decode_visits;
#[cfg(test)]
#[allow(dead_code)]
#[path = "native/expert_waves.rs"]
mod expert_waves;

use decode_slots::{Lookup, Slots};
use decode_visits::{VisitRetention, VisitScoring};
use std::fs;
use std::io::{self, BufWriter, Write};
use std::time::Instant;

const LAYERS: usize = 48;
const EXPERTS: usize = 384;
const TOP: usize = 8;

#[derive(Clone, Copy)]
enum Policy {
    Lru,
    Four,
    Decay,
    SecondRecent,
}

struct Layer {
    slots: Slots,
    history: VisitRetention,
    sizes: Vec<usize>,
    last: [u64; EXPERTS],
    second: [u64; EXPERTS],
    touched: Vec<u64>,
}

impl Layer {
    fn new(sizes: &[usize], cap: usize, policy: Policy) -> Self {
        let mut history = VisitRetention::default();
        if matches!(policy, Policy::Decay) {
            history.set_scoring(VisitScoring::Decayed);
        }
        Self {
            slots: Slots::new(cap),
            history,
            sizes: sizes.to_vec(),
            last: [0; EXPERTS],
            second: [0; EXPERTS],
            touched: vec![0; cap],
        }
    }

    fn grant(
        &mut self,
        ids: &[u32],
        position: u64,
        policy: Policy,
    ) -> Result<(u64, usize, usize), String> {
        let mut bytes = 0;
        let mut misses = 0;
        for &id in ids {
            let size = self.sizes[id as usize];
            if size != 0 && !self.slots.contains(id) {
                bytes += size as u64;
                misses += 1;
            }
        }
        let fills = match policy {
            Policy::Lru => {
                let mut count = 0;
                for &id in ids {
                    if self.sizes[id as usize] == 0 {
                        continue;
                    }
                    if let Lookup::Fill(slot) = self.slots.lookup(id, ids) {
                        self.slots.publish(slot, id);
                        count += 1;
                    }
                }
                count
            }
            Policy::Four | Policy::Decay => {
                self.history
                    .retain(
                        &mut self.slots,
                        &[(1, position)],
                        ids,
                        TOP,
                        &self.sizes,
                        |_, _| Ok(()),
                    )?
                    .1
            }
            Policy::SecondRecent => {
                // A single appearance has score zero. Recently repeated nonresident
                // experts can evict a less recently repeated owner, using past picks only.
                for &id in ids {
                    let i = id as usize;
                    self.second[i] = self.last[i];
                    self.last[i] = position;
                }
                let scores = self.second.map(|stamp| {
                    if stamp == 0 {
                        0
                    } else {
                        255u64.saturating_sub(position - stamp) as u8
                    }
                });
                self.slots
                    .retain_by_visits(
                        ids,
                        &self.sizes,
                        &scores,
                        &mut self.touched,
                        position,
                        |_, _| Ok(()),
                    )?
                    .1
            }
        };
        Ok((bytes, misses, fills))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("expected layout, route IDs, and policy".into());
    }
    let policy = match args[2].as_str() {
        "lru" => Policy::Lru,
        "four" => Policy::Four,
        "decay" => Policy::Decay,
        "second_recent" => Policy::SecondRecent,
        _ => return Err("unknown policy".into()),
    };
    let packed = fs::read(&args[0])?;
    if packed.len() != 4 * LAYERS * (EXPERTS + 1) {
        return Err("bad residency layout".into());
    }
    let layout: Vec<_> = packed
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()) as usize)
        .collect();
    let (sizes, caps) = layout.split_at(LAYERS * EXPERTS);
    let mut layers: Vec<_> = sizes
        .chunks_exact(EXPERTS)
        .zip(caps)
        .map(|(row, &cap)| Layer::new(row, cap, policy))
        .collect();
    let input = fs::read(&args[1])?;
    if input.is_empty() || input.len() % (2 * LAYERS * TOP) != 0 {
        return Err("bad route size".into());
    }
    let ids: Vec<_> = input
        .chunks_exact(2)
        .map(|x| u16::from_le_bytes(x.try_into().unwrap()) as u32)
        .collect();
    if !ids.chunks_exact(TOP).all(|row| {
        row.iter()
            .enumerate()
            .all(|(rank, &id)| id < EXPERTS as u32 && !row[..rank].contains(&id))
    }) {
        return Err("invalid top eight".into());
    }
    let mut out = BufWriter::new(io::stdout().lock());
    for (index, step) in ids.chunks_exact(LAYERS * TOP).enumerate() {
        let started = Instant::now();
        let mut by_layer = [0u64; LAYERS];
        let (mut misses, mut fills) = (0, 0);
        for (layer, picks) in step.chunks_exact(TOP).enumerate() {
            let (copied, missing, filled) = layers[layer].grant(picks, index as u64 + 1, policy)?;
            by_layer[layer] = copied;
            misses += missing;
            fills += filled;
        }
        let ns = started.elapsed().as_nanos() as u64;
        for n in [misses as u64, fills as u64, ns].iter().chain(&by_layer) {
            out.write_all(&n.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

#[test]
fn repeat_admission_protects_hits_and_priced_bypasses() {
    let mut sizes = [0; EXPERTS];
    sizes[..3].fill(10);
    let mut layer = Layer::new(&sizes, 1, Policy::SecondRecent);
    for (pos, id, expected) in [
        (1, 0, (10, 1, 1)),
        (2, 0, (0, 0, 0)),
        (3, 1, (10, 1, 0)),
        (4, 1, (10, 1, 1)),
        (5, 1, (0, 0, 0)),
    ] {
        assert_eq!(
            layer
                .grant(&[id, 10, 11, 12, 13, 14, 15, 16], pos, Policy::SecondRecent)
                .unwrap(),
            expected
        );
    }
    assert_eq!(
        layer
            .grant(&[0, 1, 10, 11, 12, 13, 14, 15], 6, Policy::SecondRecent)
            .unwrap(),
        (10, 1, 0)
    );
}
