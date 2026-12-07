//! Run the production loader's weight admission and KV-borrowed tier planner without a GPU.
include!("native_geometry.rs");

fn main() {
    let bytes = std::fs::read(std::env::args_os().nth(1).unwrap()).unwrap();
    let mut words = bytes
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize);
    let budget = words.next().unwrap();
    let page = words.next().unwrap();
    let mut rows = |n: usize, width: usize| {
        (0..n)
            .map(|_| {
                (0..width)
                    .map(|_| words.next().unwrap())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let sizes = rows(48, 384);
    let fixed = rows(48, 384)
        .into_iter()
        .map(|row| {
            row.into_iter()
                .enumerate()
                .filter_map(|(id, flag)| (flag == 1).then_some(id as u32))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let base = rows(1, 48).pop().unwrap();
    let tiers = rows(8, 48);
    assert!(words.next().is_none());
    let plan = ExpertShards::new(fixed, &sizes, 8, budget, base).unwrap();
    let cold: Vec<_> = plan.ids.iter().map(|row| 384 - row.len()).collect();
    let fixed_bytes = plan.fixed_bytes.iter().sum::<usize>();
    let base_bytes = plan
        .decode_slot_bytes
        .iter()
        .zip(&plan.decode_cache_slots)
        .map(|(s, c)| s * c)
        .sum::<usize>();
    println!("{} {} {}", fixed_bytes, base_bytes, plan.shared_bytes);
    for tier in DecodeTier::plan(
        &tiers,
        &plan.decode_cache_slots,
        &plan.decode_slot_bytes,
        &cold,
        Some(page),
    )
    .unwrap()
    {
        println!(
            "{} {} {:?}",
            tier.payload, tier.cumulative_physical, tier.offsets
        );
    }
}
