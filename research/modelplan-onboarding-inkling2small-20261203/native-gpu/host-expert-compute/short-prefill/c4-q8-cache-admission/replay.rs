mod admission;
mod decode_slots;
mod decode_visits;
use admission::{AdmissionHistory, Policy};
use decode_slots::Slots;
use decode_visits::{VisitRetention, VisitScoring};
use std::{
    env, fs,
    io::{BufWriter, Write},
};

fn words(path: &str) -> Vec<u32> {
    let raw = fs::read(path).unwrap();
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let routes = words(&args[1]);
    let prices: Vec<_> = words(&args[2]).into_iter().map(|n| n as usize).collect();
    let capacity = words(&args[3]);
    let counts: Vec<_> = words(&args[4])
        .into_iter()
        .map(|n| u16::try_from(n).unwrap())
        .collect();
    let policy = Policy {
        horizon: args[5].parse().unwrap(),
        current_quarters: args[6].parse().unwrap(),
        prior_grants: args[7].parse().unwrap(),
    };
    let mut output = BufWriter::new(fs::File::create(&args[8]).unwrap());
    assert_eq!(routes.len() % (63 * 48 * 32), 0);
    assert_eq!(prices.len(), 48 * 384);
    assert_eq!(capacity.len(), 48);
    assert_eq!(counts.len(), routes.len() / (63 * 48 * 32) * 48 * 384);
    for (cohort, prior) in routes
        .chunks_exact(63 * 48 * 32)
        .zip(counts.chunks_exact(48 * 384))
    {
        let mut layers: Vec<_> = capacity
            .iter()
            .map(|&c| {
                let mut native = VisitRetention::default();
                native.set_scoring(VisitScoring::Decayed);
                (
                    Slots::new(c as usize),
                    native,
                    AdmissionHistory::new(c as usize),
                )
            })
            .collect();
        for (step, grant) in cohort.chunks_exact(48 * 32).enumerate() {
            let members = [
                (0, step as u64),
                (1, step as u64 + 100),
                (2, step as u64 + 200),
                (3, step as u64 + 300),
            ];
            for (layer, picks) in grant.chunks_exact(32).enumerate() {
                let (slots, native, history) = &mut layers[layer];
                let sizes = &prices[layer * 384..(layer + 1) * 384];
                let mut missed = 0u64;
                for (rank, &id) in picks.iter().enumerate() {
                    if !picks[..rank].contains(&id) && !slots.contains(id) {
                        missed += sizes[id as usize] as u64;
                    }
                }
                let mut filled = 0u64;
                let fill = |id: u32, _: usize| {
                    filled += sizes[id as usize] as u64;
                    Ok(())
                };
                if policy.horizon == 0 {
                    native
                        .retain(slots, &members, picks, 8, sizes, fill)
                        .unwrap();
                } else {
                    history
                        .retain(
                            policy,
                            step as u64 + 1,
                            sizes,
                            &prior[layer * 384..(layer + 1) * 384],
                            slots,
                            picks,
                            fill,
                        )
                        .unwrap();
                }
                assert!(filled <= missed);
                for bytes in [missed, filled] {
                    output.write_all(&bytes.to_le_bytes()).unwrap();
                }
            }
        }
    }
    output.flush().unwrap();
}
