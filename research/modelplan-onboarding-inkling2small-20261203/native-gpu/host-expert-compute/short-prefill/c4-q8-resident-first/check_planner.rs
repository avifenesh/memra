#[path = "expert_waves.rs"]
mod expert_waves;

use std::{env, fs};

fn words(path: &str) -> Vec<u32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let ids = words(&args[1]);
    let states = fs::read(&args[2]).unwrap();
    let prices = words(&args[3]);
    let capacity = args[4].parse().unwrap();
    assert_eq!(ids.len(), states.len());
    assert_eq!(ids.len(), 33 * 63 * 48 * 32);
    let mut split_layers = 0usize;
    let mut ready_ranks = 0usize;
    let mut later_ranks = 0usize;
    let mut split_bytes = 0u64;
    for (i, (routed, classes)) in ids.chunks_exact(32).zip(states.chunks_exact(32)).enumerate() {
        let prices = &prices[(i % 48) * 384..(i % 48 + 1) * 384];
        let mut fills = Vec::new();
        let mut sizes = [0; 384];
        for (&id, &class) in routed.iter().zip(classes) {
            if class == 3 {
                sizes[id as usize] = prices[id as usize] as usize;
            } else if class == 2 && !fills.iter().any(|&(e, _)| e == id) {
                fills.push((id, fills.len()));
            }
        }
        let (mut waves, bank) = expert_waves::plan_uploads(routed, &sizes, capacity, true).unwrap();
        let unchanged: Vec<_> = waves.iter().map(|w| (w.pairs.clone(), w.uploads.clone())).collect();
        let split = bank == 0 && expert_waves::split_retained_only(&mut waves, routed, &fills);
        assert_eq!(split, !classes.contains(&3) && classes.contains(&2) && classes.iter().any(|c| *c < 2));
        let mut pairs: Vec<_> = waves.iter().flat_map(|w| w.pairs.iter().copied()).collect();
        pairs.sort_unstable();
        assert_eq!(pairs.as_slice(), (0..32).collect::<Vec<_>>().as_slice());
        if split {
            assert_eq!(waves.len(), 2);
            assert!(waves.iter().all(|w| w.uploads.is_empty() && !w.pairs.is_empty()));
            assert!(waves[0].pairs.iter().all(|&p| classes[p as usize] < 2));
            assert!(waves[1].pairs.iter().all(|&p| classes[p as usize] == 2));
            split_layers += 1;
            ready_ranks += waves[0].pairs.len();
            later_ranks += waves[1].pairs.len();
            split_bytes += fills.iter().map(|&(id, _)| u64::from(prices[id as usize])).sum::<u64>();
        } else {
            assert_eq!(waves.len(), unchanged.len());
            for (wave, (indices, uploads)) in waves.iter().zip(&unchanged) {
                assert_eq!((&wave.pairs, &wave.uploads), (indices, uploads));
            }
        }
    }
    println!("{} {split_layers} {ready_ranks} {later_ranks} {split_bytes}", ids.len() / 32);
}
