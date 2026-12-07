//! Emit the temporary bank boundaries and upload order from Memra's native wave planner.
#[path = "expert_waves.rs"]
mod expert_waves;

use std::{
    env, fs,
    io::{BufWriter, Write},
};

fn words(path: &str) -> Vec<u32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let routes = words(&args[1]);
    let states = fs::read(&args[2]).unwrap();
    let prices = words(&args[3]);
    let capacity = args[4].parse::<usize>().unwrap();
    assert_eq!(prices.len(), 48 * 384);
    assert_eq!(routes.len(), states.len());
    assert_eq!(routes.len() % (63 * 48 * 32), 0);
    let mut out = BufWriter::new(fs::File::create(&args[5]).unwrap());
    for (i, (ids, classes)) in routes
        .chunks_exact(32)
        .zip(states.chunks_exact(32))
        .enumerate()
    {
        let mut sizes = [0usize; 384];
        for (&id, &class) in ids.iter().zip(classes) {
            if class == 3 {
                sizes[id as usize] = prices[i % 48 * 384 + id as usize] as usize;
                assert!(sizes[id as usize] > 0);
            }
        }
        let (waves, bank) = expert_waves::plan_uploads(ids, &sizes, capacity, true).unwrap();
        // Deferral and resident-only splitting change pair membership, never temporary uploads.
        let banks: Vec<_> = waves
            .iter()
            .filter(|w| bank > 0 && !w.uploads.is_empty())
            .collect();
        out.write_all(&[u8::try_from(banks.len()).unwrap()])
            .unwrap();
        for wave in banks {
            out.write_all(&[u8::try_from(wave.uploads.len()).unwrap()])
                .unwrap();
            let mut size = 0;
            for &(id, offset) in &wave.uploads {
                assert_eq!(offset, size);
                size += sizes[id as usize];
                out.write_all(&u16::try_from(id).unwrap().to_le_bytes())
                    .unwrap();
            }
            assert!(size > 0 && size <= bank);
        }
    }
    out.flush().unwrap();
}
