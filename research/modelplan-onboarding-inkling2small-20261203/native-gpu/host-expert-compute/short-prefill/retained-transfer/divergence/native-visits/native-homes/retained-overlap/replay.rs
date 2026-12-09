#[allow(dead_code)]
mod decode_slots;
#[allow(dead_code)]
mod decode_visits;
#[allow(dead_code)]
mod expert_waves;

use std::{
    collections::BTreeSet,
    env, fs,
    io::{BufWriter, Write},
};

fn words(path: &str) -> Vec<u32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let (wire, caps, layout) = (words(&args[1]), words(&args[2]), words(&args[3]));
    let bank_capacity = args[4].parse::<usize>().unwrap();
    let mut states: Vec<_> = caps
        .iter()
        .map(|&n| {
            (
                decode_slots::Slots::new(n as usize),
                decode_visits::VisitRetention::default(),
            )
        })
        .collect();
    let mut output = BufWriter::new(fs::File::create(&args[5]).unwrap());
    assert_eq!(states.len(), 48);
    assert_eq!(wire.len() % (48 * 64), 0);
    assert_eq!(layout.len(), 48 * 384);
    for (step, grant) in wire.chunks_exact(48 * 64).enumerate() {
        for (layer, chunk) in grant.chunks_exact(64).enumerate() {
            let mut sessions = Vec::new();
            let mut routed = Vec::new();
            for (user, ranks) in chunk.chunks_exact(8).enumerate() {
                if ranks[0] != u32::MAX {
                    sessions.push((user, step as u64 + 100 * user as u64));
                    routed.extend_from_slice(ranks);
                }
            }
            let sizes: Vec<_> = layout[layer * 384..(layer + 1) * 384]
                .iter()
                .map(|&x| x as usize)
                .collect();
            let (slots, visits) = &mut states[layer];
            let ready_before: BTreeSet<_> = routed
                .iter()
                .copied()
                .filter(|&id| sizes[id as usize] == 0 || slots.contains(id))
                .collect();
            let mut fills = Vec::new();
            let (kept, count) = visits
                .retain(slots, &sessions, &routed, 8, &sizes, |id, slot| {
                    fills.push((id, slot));
                    Ok(())
                })
                .unwrap();
            assert_eq!(count, fills.len());
            assert!(fills.iter().all(|(id, _)| !ready_before.contains(id)));
            let mut costs = sizes.clone();
            for (id, _) in kept {
                costs[id as usize] = 0;
            }
            let (original, bank) =
                expert_waves::plan_uploads(&routed, &costs, bank_capacity, true).unwrap();
            let (mut candidate, other) =
                expert_waves::plan_uploads(&routed, &costs, bank_capacity, true).unwrap();
            assert_eq!(bank, other);
            let deferred = bank > 0
                && sessions.len() > 1
                && expert_waves::defer_retained_pairs(&mut candidate, &routed, &fills);
            assert_eq!(original.len(), candidate.len());
            assert!(
                original
                    .iter()
                    .zip(&candidate)
                    .all(|(a, b)| a.uploads == b.uploads)
            );
            let pairs: Vec<_> = candidate
                .iter()
                .flat_map(|w| w.pairs.iter().copied())
                .collect();
            assert_eq!(pairs.len(), routed.len());
            assert_eq!(
                pairs.iter().copied().collect::<BTreeSet<_>>(),
                (0..routed.len() as u32).collect()
            );
            let ready_ranks = if deferred {
                assert!(
                    candidate[0]
                        .pairs
                        .iter()
                        .all(|&p| ready_before.contains(&routed[p as usize]))
                );
                for &(id, _) in &fills {
                    assert!(candidate[1].pairs.iter().any(|&p| routed[p as usize] == id));
                    assert!(
                        candidate[2..]
                            .iter()
                            .all(|w| w.pairs.iter().all(|&p| routed[p as usize] != id))
                    );
                }
                candidate[0].pairs.len()
            } else {
                0
            };
            let retained_bytes: usize = fills.iter().map(|(id, _)| sizes[*id as usize]).sum();
            let bank_bytes: usize = original
                .iter()
                .flat_map(|w| &w.uploads)
                .map(|(id, _)| sizes[*id as usize])
                .sum();
            for v in [
                step,
                layer,
                sessions.len(),
                fills.len(),
                retained_bytes,
                bank_bytes,
                usize::from(deferred),
                ready_ranks,
                original.len(),
            ] {
                output.write_all(&(v as u64).to_le_bytes()).unwrap();
            }
        }
    }
}
