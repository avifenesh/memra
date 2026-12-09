//! Schedule a layer's routed pairs while each host expert is in the shared upload slab.
//! The original pair index carries the token row and the rank used by the final sum.

#[derive(Default, Debug)]
pub struct ExpertWave {
    pub uploads: Vec<(u32, usize)>,
    pub pairs: Vec<u32>,
}

impl ExpertWave {
    /// All copies of an expert within this run reference the same wave-local storage.
    pub(super) fn descriptors<E>(
        &self,
        routed: &[u32],
        mut resolve: impl FnMut(u32, &mut [u64; 12]) -> Result<(), E>,
    ) -> Result<Vec<u64>, E> {
        let mut result = Vec::with_capacity(self.pairs.len() * 12);
        let mut previous = None;
        let mut planes = [0; 12];
        for &pair in &self.pairs {
            let id = routed[pair as usize];
            if previous != Some(id) {
                resolve(id, &mut planes)?;
                previous = Some(id);
            }
            result.extend_from_slice(&planes);
        }
        Ok(result)
    }
}

fn pair_positions(routed: &[u32], experts: usize) -> Result<Vec<Vec<u32>>, &'static str> {
    let mut positions = vec![Vec::new(); experts];
    for (pair, &id) in routed.iter().enumerate() {
        positions
            .get_mut(id as usize)
            .ok_or("routed expert out of range")?
            .push(u32::try_from(pair).map_err(|_| "too many expert pairs")?);
    }
    Ok(positions)
}

/// Send every use of a selected cold expert to the host over this prompt grant.
/// An expert left partly on the GPU would still require its entire upload.
/// Preserve the rank order and leave at least one device rank in each row.
pub(super) fn whole_cold_ranks(
    routed: &[u32],
    experts: usize,
    top: usize,
    limit: usize,
    max_uses: usize,
    cold_priority: impl Fn(u32) -> Option<usize>,
) -> Result<Vec<Vec<usize>>, &'static str> {
    if top == 0 || !routed.len().is_multiple_of(top) {
        return Err("invalid prompt expert ranks");
    }
    let positions = pair_positions(routed, experts)?;
    let mut ranked = Vec::new();
    for (id, pairs) in positions.iter().enumerate() {
        if !pairs.is_empty()
            && pairs.len() <= max_uses
            && let Some(priority) = cold_priority(id as u32)
        {
            ranked.push((pairs.len(), std::cmp::Reverse(priority), id));
        }
    }
    ranked.sort_unstable();
    let mut ranks = vec![Vec::new(); routed.len() / top];
    let limit = limit.min(top - 1);
    for (_, _, id) in ranked {
        let pairs = &positions[id];
        if pairs
            .chunk_by(|a, b| *a as usize / top == *b as usize / top)
            .any(|group| ranks[group[0] as usize / top].len() + group.len() > limit)
        {
            continue;
        }
        for &pair in pairs {
            let pair = pair as usize;
            ranks[pair / top].push(pair % top);
        }
    }
    for row in &mut ranks {
        row.sort_unstable();
    }
    Ok(ranks)
}

/// A byte-limited LRU holds a whole wave while its kernels run. Consume hits before any
/// cold load can evict them. Within each cohort, finish with the most recently routed
/// experts so the next prompt chunk inherits the same recency signal as token order.
pub fn plan_cached(
    routed: &[u32],
    experts: usize,
    capacity: usize,
    state: impl Fn(usize) -> (bool, usize),
) -> Result<Vec<ExpertWave>, &'static str> {
    let mut selected = Vec::new();
    for (id, pairs) in pair_positions(routed, experts)?.into_iter().enumerate() {
        if let Some(&last) = pairs.last() {
            let (resident, bytes) = state(id);
            if bytes == 0 || bytes > capacity {
                return Err("routed expert does not fit layer cache");
            }
            selected.push((!resident, last, bytes, pairs));
        }
    }
    selected.sort_unstable_by_key(|(cold, last, _, _)| (*cold, *last));
    let mut waves = Vec::new();
    let mut wave = ExpertWave::default();
    let mut used = 0;
    for (_, _, bytes, pairs) in selected {
        if used > capacity - bytes {
            waves.push(std::mem::take(&mut wave));
            used = 0;
        }
        used += bytes;
        wave.pairs.extend(pairs);
    }
    if !wave.pairs.is_empty() {
        waves.push(wave);
    }
    Ok(waves)
}

/// Group only the device-owned router ranks and remap them to the original
/// token/rank positions used by projection, activation and the final reduction.
pub fn plan_cached_selected(
    routed: &[u32],
    positions: &[u32],
    experts: usize,
    capacity: usize,
    max_pairs: usize,
    state: impl Fn(usize) -> (bool, usize),
) -> Result<Vec<ExpertWave>, &'static str> {
    if max_pairs == 0 {
        return Err("invalid device pair selection");
    }
    let selected = selected_ids(routed, positions)?;
    let mut result = Vec::new();
    for wave in plan_cached(&selected, experts, capacity, state)? {
        for part in wave.pairs.chunks(max_pairs) {
            result.push(ExpertWave {
                pairs: part.iter().map(|&p| positions[p as usize]).collect(),
                uploads: Vec::new(),
            });
        }
    }
    Ok(result)
}

pub(super) fn selected_ids(routed: &[u32], positions: &[u32]) -> Result<Vec<u32>, &'static str> {
    if positions.windows(2).any(|p| p[0] >= p[1]) {
        return Err("invalid device pair selection");
    }
    positions
        .iter()
        .map(|&p| {
            routed
                .get(p as usize)
                .copied()
                .ok_or("device pair exceeds routed input")
        })
        .collect()
}

/// Keep each staged expert in the shared slab while all its GPU-owned pairs run.
/// Host-owned pairs still occupy their original slots in the final ordered sum.
pub fn plan_staged_selected(
    routed: &[u32],
    positions: &[u32],
    host_sizes: &[usize],
    capacity: usize,
) -> Result<Vec<ExpertWave>, &'static str> {
    let mut waves = plan(&selected_ids(routed, positions)?, host_sizes, capacity)?;
    restore_pair_positions(&mut waves, positions);
    Ok(waves)
}

/// Use the same two-bank schedule as GPU-only prefill while retaining mixed-rank indices.
pub(super) fn plan_banked_selected(
    routed: &[u32],
    positions: &[u32],
    host_sizes: &[usize],
    capacity: usize,
) -> Result<(Vec<ExpertWave>, usize), &'static str> {
    let (mut waves, bank) = plan_banked(&selected_ids(routed, positions)?, host_sizes, capacity)?;
    restore_pair_positions(&mut waves, positions);
    Ok((waves, bank))
}

/// Restore each GPU-owned pair's index in the original mixed CPU/GPU route.
pub(super) fn restore_pair_positions(waves: &mut [ExpertWave], positions: &[u32]) {
    for wave in waves {
        for pair in &mut wave.pairs {
            *pair = positions[*pair as usize];
        }
    }
}

pub fn plan(
    routed: &[u32],
    host_sizes: &[usize],
    capacity: usize,
) -> Result<Vec<ExpertWave>, &'static str> {
    if routed.is_empty() {
        return Ok(Vec::new());
    }
    u32::try_from(routed.len() - 1).map_err(|_| "too many expert pairs")?;
    // Assign each expert a contiguous destination in its wave, then scatter the original
    // pair indices directly into the final buffers. Within an expert, rank order is stable.
    let mut bins = vec![(0usize, 0usize); host_sizes.len()];
    for &id in routed {
        bins.get_mut(id as usize)
            .ok_or("routed expert out of range")?
            .1 += 1;
    }
    let mut wave = ExpertWave::default();
    let mut pair_count = 0;
    for (bin, &size) in bins.iter_mut().zip(host_sizes) {
        if size == 0 {
            let count = bin.1;
            bin.1 = pair_count;
            pair_count += count;
        }
    }
    let mut waves = Vec::new();
    let mut end: usize = 0;
    for (id, (bin, &size)) in bins.iter_mut().zip(host_sizes).enumerate() {
        if size == 0 || bin.1 == 0 {
            continue;
        }
        if size > capacity {
            return Err("expert exceeds shared upload slab");
        }
        let mut offset = end
            .checked_next_multiple_of(4)
            .ok_or("slab offset overflow")?;
        if offset > capacity - size {
            wave.pairs.resize(pair_count, 0);
            waves.push(std::mem::take(&mut wave));
            pair_count = 0;
            offset = 0;
        }
        let count = bin.1;
        *bin = (waves.len(), pair_count);
        pair_count += count;
        wave.uploads.push((id as u32, offset));
        end = offset + size;
    }
    wave.pairs.resize(pair_count, 0);
    waves.push(wave);
    for (pair, &id) in routed.iter().enumerate() {
        let (wave, cursor) = &mut bins[id as usize];
        waves[*wave].pairs[*cursor] = pair as u32;
        *cursor += 1;
    }
    Ok(waves)
}

/// Plan uploads for the experts still missing after any retained slots were filled.
pub(super) fn plan_uploads(
    routed: &[u32],
    sizes: &[usize],
    capacity: usize,
    banked: bool,
) -> Result<(Vec<ExpertWave>, usize), &'static str> {
    if banked {
        plan_banked(routed, sizes, capacity)
    } else {
        plan(routed, sizes, capacity).map(|waves| (waves, 0))
    }
}

/// Split the existing upload slab into two aligned banks. A resident-only leading wave
/// can execute immediately. A routed expert larger than a bank uses the original plan.
/// Returning zero bank bytes keeps full-slab execution for this layer and chunk.
pub(super) fn plan_banked(
    routed: &[u32],
    sizes: &[usize],
    capacity: usize,
) -> Result<(Vec<ExpertWave>, usize), &'static str> {
    let bank = (capacity / 2) & !3;
    if bank == 0
        || routed
            .iter()
            .any(|&id| sizes.get(id as usize).is_none_or(|&n| n > bank))
    {
        return plan(routed, sizes, capacity).map(|waves| (waves, 0));
    }
    let mut waves = plan(routed, sizes, bank)?;
    let Some(first) = waves.first_mut() else {
        return Ok((waves, 0));
    };
    if first.uploads.is_empty() {
        return Ok((waves, 0));
    }
    let resident = first
        .pairs
        .partition_point(|&p| sizes[routed[p as usize] as usize] == 0);
    if resident > 0 {
        let cold = first.pairs.split_off(resident);
        let pairs = std::mem::replace(&mut first.pairs, cold);
        waves.insert(
            0,
            ExpertWave {
                pairs,
                uploads: Vec::new(),
            },
        );
    }
    Ok((waves, bank))
}

/// Keep ready ranks in the leading wave. Its kernels can run while newly admitted slots
/// and the first cold bank are populated. Both sets of consumers use the same existing fence.
pub(super) fn defer_retained_pairs(
    waves: &mut [ExpertWave],
    routed: &[u32],
    fills: &[(u32, usize)],
) -> bool {
    let [ready, cold, ..] = waves else {
        return false;
    };
    if !ready.uploads.is_empty() || cold.uploads.is_empty() || fills.is_empty() {
        return false;
    }
    let pending = |pair: &u32| fills.iter().any(|&(id, _)| id == routed[*pair as usize]);
    if ready.pairs.iter().all(pending) {
        return false;
    }
    let (later, now): (Vec<_>, Vec<_>) = ready.pairs.iter().copied().partition(pending);
    if later.is_empty() {
        return false;
    }
    ready.pairs = now;
    cold.pairs.extend(later);
    true
}

/// Run ranks with valid weights before the retained fills when a layer has no temporary uploads.
pub(super) fn split_retained_only(
    waves: &mut Vec<ExpertWave>,
    routed: &[u32],
    fills: &[(u32, usize)],
) -> bool {
    let [wave] = waves.as_mut_slice() else {
        return false;
    };
    if !wave.uploads.is_empty() || fills.is_empty() {
        return false;
    }
    let (later, ready): (Vec<_>, Vec<_>) = wave
        .pairs
        .iter()
        .copied()
        .partition(|&pair| fills.iter().any(|&(id, _)| id == routed[pair as usize]));
    if ready.is_empty() || later.is_empty() {
        return false;
    }
    wave.pairs = ready;
    waves.push(ExpertWave {
        pairs: later,
        uploads: Vec::new(),
    });
    true
}

/// Put half the resident tiles before the first upload and the rest halfway through the cold
/// sequence. The second resident wave costs one extra pair of metadata copies for the layer.
pub(super) fn spread_resident_tiles(waves: &mut Vec<ExpertWave>, tile: usize) {
    if tile == 0 || waves.len() < 3 || !waves[0].uploads.is_empty() || waves[0].pairs.len() <= tile
    {
        return;
    }
    let cold_count = waves.len() - 1;
    let first_tiles = waves[0].pairs.len().div_ceil(tile).div_ceil(2);
    let pairs = waves[0].pairs.split_off(first_tiles * tile);
    waves.insert(
        1 + cold_count / 2,
        ExpertWave {
            uploads: Vec::new(),
            pairs,
        },
    );
}

#[cfg(test)]
mod tests {
    #[test]
    fn retained_only_waves_keep_all_original_rank_positions() {
        let routed = [3, 5, 5, 7, 3, 7];
        let fills = [(3, 0), (7, 1)];
        let (mut waves, bank) = super::plan_banked(&routed, &[0; 8], 128).unwrap();
        assert_eq!(bank, 0);
        assert!(super::split_retained_only(&mut waves, &routed, &fills));
        assert_eq!(waves[0].pairs, [1, 2]);
        assert_eq!(waves[1].pairs, [0, 4, 3, 5]);
        assert!(waves.iter().all(|wave| wave.uploads.is_empty()));
        assert!(!super::split_retained_only(&mut waves, &routed, &fills));
        let (mut single, _) = super::plan_banked(&routed, &[0; 8], 128).unwrap();
        let original = single[0].pairs.clone();
        for fills in [&[(3, 0), (5, 1), (7, 2)][..], &[(4, 0)], &[]] {
            assert!(!super::split_retained_only(&mut single, &routed, fills));
            assert_eq!(single[0].pairs, original);
        }
        single[0].uploads.push((5, 0));
        assert!(!super::split_retained_only(&mut single, &routed, &fills));
    }

    #[test]
    fn resident_tiles_spread_before_copies_and_keep_every_router_slot() {
        let mut waves = vec![super::ExpertWave {
            uploads: vec![],
            pairs: (0..11).collect(),
        }];
        waves.extend((11..15).map(|id| super::ExpertWave {
            uploads: vec![(id, 0)],
            pairs: vec![id],
        }));
        super::spread_resident_tiles(&mut waves, 4);
        let pairs: Vec<_> = waves.iter().map(|w| w.pairs.clone()).collect();
        assert_eq!(
            pairs,
            [
                vec![0, 1, 2, 3, 4, 5, 6, 7],
                vec![11],
                vec![12],
                vec![8, 9, 10],
                vec![13],
                vec![14]
            ]
        );
        assert_eq!(
            waves
                .iter()
                .flat_map(|w| w.uploads.iter().copied())
                .collect::<Vec<_>>(),
            [(11, 0), (12, 0), (13, 0), (14, 0)]
        );
    }
    #[test]
    fn host_owns_all_uses_or_leaves_the_whole_expert_on_device() {
        // Expert zero is resident, expert one occurs three times, and two is shared by two rows.
        let ids = [4, 2, 1, 0, 2, 1, 0, 3, 5, 1, 0, 0];
        let eligible = |id| (id != 0).then_some(10 - id as usize);
        let one = super::whole_cold_ranks(&ids, 6, 4, 1, 2, eligible).unwrap();
        assert_eq!(one, [vec![0], vec![3], vec![0]]);
        let two = super::whole_cold_ranks(&ids, 6, 4, 2, 2, eligible).unwrap();
        assert_eq!(two, [vec![0, 1], vec![0, 3], vec![0]]);
        assert_eq!(
            super::whole_cold_ranks(&[1, 1, 2], 3, 3, 1, 2, eligible).unwrap(),
            [vec![2]]
        );
        assert!(super::whole_cold_ranks(&[8], 6, 1, 1, 4, eligible).is_err());
    }

    #[test]
    fn descriptor_runs_preserve_pair_order_and_resolve_again_on_the_next_wave() {
        let wave = super::ExpertWave {
            pairs: vec![2, 0, 1, 3],
            ..Default::default()
        };
        let routed = [7, 2, 7, 7];
        for base in [100, 900] {
            let mut calls = Vec::new();
            let actual = wave
                .descriptors(&routed, |id, words| {
                    calls.push(id);
                    *words = std::array::from_fn(|n| base + u64::from(id) * 12 + n as u64);
                    Ok::<_, ()>(())
                })
                .unwrap();
            assert_eq!(calls, [7, 2, 7]);
            let expected = wave
                .pairs
                .iter()
                .flat_map(|&p| (0..12).map(move |n| base + u64::from(routed[p as usize]) * 12 + n));
            assert!(actual.into_iter().eq(expected));
        }
    }

    #[test]
    fn fixed_shards_share_only_gpu_selected_experts_across_rows() {
        let routed = [1, 2, 0, 3, 2, 1, 3, 0];
        let positions = [0, 2, 3, 5, 6, 7];
        let waves = super::plan_staged_selected(&routed, &positions, &[0, 7, 13, 9], 12).unwrap();
        assert_eq!(waves.len(), 2);
        assert_eq!(waves[0].uploads, [(1, 0)]);
        assert_eq!(waves[1].uploads, [(3, 0)]);
        assert_eq!(waves[0].pairs, [2, 7, 0, 5]);
        assert_eq!(waves[1].pairs, [3, 6]);
        assert!(
            super::plan_staged_selected(&routed, &[], &[0, 7, 13, 9], 0)
                .unwrap()
                .is_empty()
        );
        assert!(super::plan_staged_selected(&routed, &[2, 2], &[0, 7, 13, 9], 12).is_err());
        assert!(super::plan_staged_selected(&routed, &[8], &[0, 7, 13, 9], 12).is_err());
    }

    #[test]
    fn nonretained_split_banks_only_gpu_owned_experts_and_preserves_rank_slots() {
        let ids = [1, 2, 0, 3, 2, 1, 3, 0];
        let keep = [0, 2, 3, 5, 6, 7];
        let sizes = [0, 7, 100, 9];
        let (waves, bank) = super::plan_banked_selected(&ids, &keep, &sizes, 24).unwrap();
        assert_eq!(bank, 12);
        assert_eq!(waves.len(), 3);
        assert!(waves[0].uploads.is_empty());
        assert_eq!(waves[0].pairs, [2, 7]);
        assert_eq!(waves[1].uploads, [(1, 0)]);
        assert_eq!(waves[1].pairs, [0, 5]);
        assert_eq!(waves[2].uploads, [(3, 0)]);
        assert_eq!(waves[2].pairs, [3, 6]);
        let (fallback, bank) = super::plan_banked_selected(&ids, &keep, &sizes, 16).unwrap();
        assert_eq!(bank, 0);
        let single = super::plan_staged_selected(&ids, &keep, &sizes, 16).unwrap();
        assert_eq!(fallback.len(), single.len());
        for (actual, expected) in fallback.iter().zip(single) {
            assert_eq!(actual.uploads, expected.uploads);
            assert_eq!(actual.pairs, expected.pairs);
        }
        assert!(super::plan_banked_selected(&ids, &[2, 2], &sizes, 24).is_err());
        assert!(super::plan_banked_selected(&ids, &[8], &sizes, 24).is_err());
        let (empty, bank) = super::plan_banked_selected(&ids, &[], &sizes, 0).unwrap();
        assert!(empty.is_empty());
        assert_eq!(bank, 0);
    }

    #[test]
    fn retained_uploads_keep_original_rank_and_stage_each_missing_expert_once() {
        let routed = [4, 2, 3, 1, 2, 0, 4, 3, 1];
        let positions = [0, 2, 3, 5, 6, 7, 8];
        let ids = super::selected_ids(&routed, &positions).unwrap();
        // Experts 0 and 4 already have descriptors. Expert 2 belongs to the CPU.
        let sizes = [0, 8, 256, 8, 0];
        for (capacity, banked, expected_bank) in [(19, true, 8), (13, true, 0), (19, false, 0)] {
            let (mut waves, bank) = super::plan_uploads(&ids, &sizes, capacity, banked).unwrap();
            assert_eq!(bank, expected_bank);
            super::restore_pair_positions(&mut waves, &positions);
            let mut pairs: Vec<_> = waves.iter().flat_map(|wave| &wave.pairs).copied().collect();
            pairs.sort_unstable();
            assert_eq!(pairs, positions);
            let mut cold: Vec<_> = waves
                .iter()
                .flat_map(|wave| &wave.uploads)
                .map(|u| u.0)
                .collect();
            cold.sort_unstable();
            assert_eq!(cold, [1, 3]);
            if bank > 0 {
                assert!(waves[0].uploads.is_empty());
                assert!(
                    waves[0]
                        .pairs
                        .iter()
                        .all(|&p| sizes[routed[p as usize] as usize] == 0)
                );
                assert!(
                    waves
                        .iter()
                        .flat_map(|w| &w.uploads)
                        .all(|&(id, offset)| offset + sizes[id as usize] <= bank)
                );
            }
        }
    }

    #[test]
    fn split_device_waves_keep_original_ranks_when_an_expert_exceeds_the_pair_workspace() {
        let routed = [4, 0, 1, 4, 2, 0, 1, 0, 3, 0, 4, 0];
        let positions = [1, 2, 5, 7, 8, 9, 11];
        let waves =
            super::plan_cached_selected(&routed, &positions, 5, 5, 2, |id| (id == 1, 2)).unwrap();
        let mut all = Vec::new();
        for wave in &waves {
            assert!(wave.pairs.len() <= 2);
            all.extend_from_slice(&wave.pairs);
        }
        assert_eq!(all[0], 2);
        all.sort_unstable();
        assert_eq!(all, positions);
        assert!(super::plan_cached_selected(&routed, &[2, 2], 5, 5, 2, |_| (false, 2)).is_err());
        assert!(super::plan_cached_selected(&routed, &[20], 5, 5, 2, |_| (false, 2)).is_err());
    }

    use super::*;

    #[test]
    fn cached_waves_consume_hits_first_and_fit_actual_mixed_sizes() {
        let routes = [1, 0, 2, 1, 3, 0, 1, 3];
        let state = [(true, 3), (false, 7), (true, 4), (false, 6)];
        let waves = plan_cached(&routes, 4, 10, |id| state[id]).unwrap();
        let pairs: Vec<_> = waves.iter().map(|w| w.pairs.as_slice()).collect();
        assert_eq!(pairs, [&[2, 1, 5][..], &[0, 3, 6], &[4, 7]]);
        assert!(plan_cached(&[4], 4, 10, |id| state[id]).is_err());
        assert!(plan_cached(&[1], 4, 6, |id| state[id]).is_err());
    }

    #[test]
    fn scatters_mixed_sizes_and_repeated_routes_without_aliasing() {
        let routes = [3, 2, 1, 0, 1, 3, 3, 0, 2, 1];
        let sizes = [0, 7, 4, 8];
        let waves = plan(&routes, &sizes, 12).unwrap();
        assert_eq!(waves.len(), 2);
        assert_eq!(waves[0].uploads, [(1, 0), (2, 8)]);
        assert_eq!(waves[1].uploads, [(3, 0)]);
        let mut result = vec![None; routes.len()];
        for wave in waves {
            for p in wave.pairs {
                let id = routes[p as usize];
                assert!(sizes[id as usize] == 0 || wave.uploads.iter().any(|x| x.0 == id));
                assert!(result[p as usize].replace(id).is_none());
            }
        }
        assert!(result.into_iter().eq(routes.map(Some)));
    }

    #[test]
    fn banked_plan_separates_residents_and_preserves_original_ranks_and_upload_bounds() {
        let sizes = [0, 6, 0, 8, 4];
        let routed = [3, 0, 1, 4, 0, 2, 1, 3];
        let (waves, bank) = super::plan_banked(&routed, &sizes, 19).unwrap();
        assert_eq!(bank, 8);
        assert_eq!(waves[0].pairs, [1, 4, 5]);
        assert!(waves[0].uploads.is_empty());
        let mut seen = vec![false; routed.len()];
        for wave in waves {
            for &(id, offset) in &wave.uploads {
                assert!(offset % 4 == 0 && offset + sizes[id as usize] <= bank);
            }
            for pair in wave.pairs {
                let id = routed[pair as usize];
                assert!(sizes[id as usize] == 0 || wave.uploads.iter().any(|r| r.0 == id));
                assert!(!std::mem::replace(&mut seen[pair as usize], true));
            }
        }
        assert!(seen.into_iter().all(|yes| yes));
        assert_eq!(super::plan_banked(&[1], &[0, 9], 16).unwrap().1, 0);
        assert_eq!(super::plan_banked(&[0], &[0, 9], 16).unwrap().1, 0);
        assert!(super::plan_banked(&[2], &[0, 9], 16).is_err());
        assert!(super::plan_banked(&[1], &[0, 17], 16).is_err());
    }

    #[test]
    fn deferred_retention_keeps_bank_geometry_and_groups_repeated_ranks() {
        let routed = [3, 1, 0, 3, 2, 1, 0];
        let plan = || super::plan_banked(&routed, &[0, 0, 8, 8], 16).unwrap().0;
        let mut waves = plan();
        assert!(super::defer_retained_pairs(&mut waves, &routed, &[(1, 7)]));
        assert_eq!(waves[0].pairs, [2, 6]);
        assert_eq!(waves[1].pairs, [4, 1, 5]);
        assert_eq!(waves[2].pairs, [0, 3]);
        for (before, after) in plan().iter().zip(&waves) {
            assert_eq!(before.uploads, after.uploads);
        }
        for unavailable in [vec![], vec![(0, 4), (1, 7)], vec![(3, 0)]] {
            let mut waves = plan();
            assert!(!super::defer_retained_pairs(
                &mut waves,
                &routed,
                &unavailable
            ));
            assert_eq!(waves[0].pairs, [2, 6, 1, 5]);
        }
        let mut no_bank = plan();
        no_bank.truncate(1);
        assert!(!super::defer_retained_pairs(
            &mut no_bank,
            &routed,
            &[(1, 7)]
        ));
    }

    #[test]
    fn accepts_resident_only_and_rejects_invalid_experts_or_capacity() {
        assert_eq!(plan(&[1, 0, 1], &[0, 0], 0).unwrap()[0].pairs, [1, 0, 2]);
        assert!(plan(&[], &[], 0).unwrap().is_empty());
        assert!(plan(&[2], &[4], 4).is_err());
        assert!(plan(&[0], &[5], 4).is_err());
    }
}
