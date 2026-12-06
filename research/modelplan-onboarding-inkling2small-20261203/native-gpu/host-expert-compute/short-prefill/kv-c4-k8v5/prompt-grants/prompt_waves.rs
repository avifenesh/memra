#[allow(dead_code)]
mod expert_waves;

use std::{env, fs};

fn words(file: &str) -> Vec<u32> {
    let data = fs::read(file).unwrap();
    assert!(data.len().is_multiple_of(4));
    data.chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    let ids = words(&args[0]);
    let gpu = words(&args[1]);
    let sizes: Vec<usize> = words(&args[2]).into_iter().map(|n| n as usize).collect();
    let (waves, bank) =
        expert_waves::plan_banked_selected(&ids, &gpu, &sizes, args[3].parse().unwrap()).unwrap();
    println!("{bank}");
    for wave in waves {
        let mut bytes = 0;
        for (id, offset) in wave.uploads {
            assert_eq!(offset, bytes);
            bytes += sizes[id as usize];
            print!(" {id}");
        }
        if bytes > 0 {
            assert!(bytes <= bank);
            println!();
        }
    }
}
