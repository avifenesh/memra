//! Replay the production bank and deferral planners on each four-user layer.
#[path = "expert_waves.rs"]
mod expert_waves;

use std::{env, fs, io::Write};

fn words(path: &str) -> Vec<u32> {
    let raw = fs::read(path).unwrap();
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let routes = words(&args[1]);
    let states = fs::read(&args[2]).unwrap();
    let prices = words(&args[3]);
    let capacity = args[4].parse::<usize>().unwrap();
    assert_eq!(prices.len(), 48 * 384);
    assert_eq!(routes.len(), states.len());
    let mut output = fs::File::create(&args[5]).unwrap();
    let mut flags = Vec::with_capacity(routes.len() / 32);
    for (i, (ids, classes)) in routes.chunks_exact(32).zip(states.chunks_exact(32)).enumerate() {
        let mut sizes = [0usize; 384];
        let mut fills = Vec::new();
        for (&id, &class) in ids.iter().zip(classes) {
            if class == 2 && !fills.iter().any(|&(previous, _)| previous == id) {
                // The production deferral decision uses the expert id from each pair.
                fills.push((id, fills.len()));
            }
            if class == 3 {
                sizes[id as usize] = prices[i % 48 * 384 + id as usize] as usize;
                assert!(sizes[id as usize] > 0);
            }
        }
        let (mut waves, bank) = expert_waves::plan_uploads(ids, &sizes, capacity, true).unwrap();
        let deferred = bank > 0 && expert_waves::defer_retained_pairs(&mut waves, ids, &fills);
        flags.push(u8::from(bank > 0) | (u8::from(deferred) << 1));
    }
    output.write_all(&flags).unwrap();
}
