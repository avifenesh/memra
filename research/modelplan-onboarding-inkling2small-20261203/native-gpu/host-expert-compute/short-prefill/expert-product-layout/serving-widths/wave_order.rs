//! Replay exact slot transitions and report the GPU descriptor positions for each wave.
#[path = "../../c1-q8-expert-residency/native/decode_slots.rs"]
mod decode_slots;
#[path = "../../c1-q8-expert-residency/native/decode_visits.rs"]
mod decode_visits;
#[path = "../../c1-q8-expert-residency/native/expert_waves.rs"]
mod expert_waves;

use decode_slots::Slots;
use decode_visits::{VisitRetention, VisitScoring};
use std::{
    env, fs,
    io::{BufWriter, Write},
};

fn words(path: &str) -> Vec<u32> {
    let data = fs::read(path).unwrap();
    assert_eq!(data.len() % 4, 0);
    data.chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let resident_first = args[7].parse::<bool>().unwrap();
    let prices = words(&args[1]);
    let caps = words(&args[2]);
    let routes = words(&args[3]);
    let at = words(&args[4]);
    let slab = args[5].parse::<usize>().unwrap();
    assert_eq!(
        (prices.len(), caps.len(), routes.len(), at.len()),
        (48 * 384, 48, 63 * 48 * 32, 63 * 4 * 2)
    );
    let mut output = BufWriter::new(fs::File::create(&args[6]).unwrap());
    let mut caches: Vec<_> = caps
        .iter()
        .map(|&n| {
            let mut retention = VisitRetention::default();
            retention.set_scoring(VisitScoring::Decayed);
            (Slots::new(n as usize), retention)
        })
        .collect();
    for (grant, picks) in routes.chunks_exact(48 * 32).enumerate() {
        let sessions: Vec<_> = at[grant * 8..(grant + 1) * 8]
            .chunks_exact(2)
            .map(|r| (r[0] as usize, u64::from(r[1])))
            .collect();
        for (layer, ids) in picks.chunks_exact(32).enumerate() {
            let (slots, votes) = &mut caches[layer];
            let prices: Vec<_> = prices[layer * 384..(layer + 1) * 384]
                .iter()
                .map(|&x| x as usize)
                .collect();
            let mut temporary = vec![0; 384];
            for &id in ids {
                if !slots.contains(id) {
                    temporary[id as usize] = prices[id as usize];
                }
            }
            let total: usize = temporary.iter().sum();
            let misses = temporary.iter().filter(|&&bytes| bytes > 0).count();
            let mut fills = Vec::new();
            votes
                .retain(slots, &sessions, ids, 8, &prices, |id, slot| {
                    assert!(temporary[id as usize] > 0);
                    temporary[id as usize] = 0;
                    fills.push((id, slot));
                    Ok(())
                })
                .unwrap();
            let (mut waves, bank) =
                expert_waves::plan_uploads(ids, &temporary, slab, true).unwrap();
            let deferred = bank > 0 && expert_waves::defer_retained_pairs(&mut waves, ids, &fills);
            if resident_first && bank == 0 && !fills.is_empty() {
                expert_waves::split_retained_only(&mut waves, ids, &fills);
            }
            let pinned: usize = if deferred {
                fills.iter().map(|&(id, _)| prices[id as usize]).sum()
            } else {
                0
            };
            let gathered: usize = if bank > 0 { temporary.iter().sum() } else { 0 };
            write!(
                output,
                "{}\t{}\t{}\t{}\t{}\t{}",
                grant + 1,
                layer,
                total,
                pinned,
                gathered,
                misses
            )
            .unwrap();
            let mut visited = [false; 32];
            for wave in waves {
                assert!(!wave.pairs.is_empty());
                write!(output, "\t").unwrap();
                for (i, pair) in wave.pairs.into_iter().enumerate() {
                    assert!(!std::mem::replace(&mut visited[pair as usize], true));
                    if i > 0 {
                        write!(output, ",").unwrap();
                    }
                    write!(output, "{pair}").unwrap();
                }
            }
            assert!(visited.iter().all(|&v| v));
            writeln!(output).unwrap();
        }
    }
}
