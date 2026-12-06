//! Compare two CPU rank assignments against the byte-limited device cache.

#[derive(Clone, Copy)]
pub struct ExpertCost {
    pub host_bytes: usize,
    pub upload_bytes: usize,
    pub priority: Option<usize>,
}

pub struct CacheState<'a> {
    pub capacity: usize,
    pub wave_rows: usize,
    /// Pair workspace limit when remaining GPU ranks are grouped by expert.
    pub expert_wave_pairs: Option<usize>,
    /// Actual sizes of existing entries in LRU order, oldest first.
    pub entries: &'a [(u32, usize)],
}

pub struct Choice {
    pub ranks: Vec<u64>,
    pub grouped: bool,
    pub baseline_gpu: usize,
    pub baseline_host: usize,
    pub selected_gpu: usize,
    pub selected_host: usize,
}

fn tiles(uses: usize, width: usize) -> usize {
    uses / width + (uses % width).count_ones() as usize
}

fn host_cost(
    routed: &[u32],
    masks: &[u64],
    top: usize,
    width: usize,
    experts: &[ExpertCost],
) -> usize {
    let mut counts = vec![0usize; experts.len()];
    let mut total = 0;
    let mut used = Vec::new();
    for (ids, chunk) in routed.chunks(16 * top).zip(masks.chunks(16)) {
        for (row, &mask) in ids.chunks_exact(top).zip(chunk) {
            for (rank, &id) in row.iter().enumerate() {
                if mask & (1 << rank) != 0 {
                    let count = &mut counts[id as usize];
                    if *count == 0 {
                        used.push(id as usize);
                    }
                    *count += 1;
                }
            }
        }
        for id in used.drain(..) {
            total += tiles(std::mem::take(&mut counts[id]), width) * experts[id].host_bytes;
        }
    }
    total
}

fn group_ranks(
    routed: &[u32],
    top: usize,
    limit: usize,
    width: usize,
    experts: &[ExpertCost],
) -> Option<Vec<u64>> {
    let mut masks = vec![0u64; routed.len() / top];
    let mut visits = vec![0u16; experts.len()];
    let mut max_rank = vec![0usize; experts.len()];
    let mut ids = Vec::new();
    let mut accepted = vec![false; experts.len()];
    for (routes, output) in routed.chunks(16 * top).zip(masks.chunks_mut(16)) {
        for (row, ranks) in routes.chunks_exact(top).enumerate() {
            for (rank, &id) in ranks.iter().enumerate() {
                let id = id as usize;
                if experts[id].priority.is_none() {
                    continue;
                }
                if visits[id] & (1 << row) != 0 {
                    return None;
                }
                if visits[id] == 0 {
                    ids.push(id);
                }
                visits[id] |= 1 << row;
                max_rank[id] = max_rank[id].max(rank);
            }
        }
        ids.sort_unstable_by(|&a, &b| {
            let na = visits[a].count_ones() as usize;
            let nb = visits[b].count_ones() as usize;
            let value = |id: usize, count: usize, other: usize| {
                experts[id].priority.unwrap() as u128 * count as u128 * tiles(other, width) as u128
            };
            value(b, nb, na)
                .cmp(&value(a, na, nb))
                .then_with(|| max_rank[b].cmp(&max_rank[a]))
                .then_with(|| a.cmp(&b))
        });
        let mut used = [0usize; 16];
        let mut full = 0u16;
        for &id in &ids {
            let rows = visits[id];
            if rows & full != 0 {
                continue;
            }
            accepted[id] = true;
            let mut bits = rows;
            while bits != 0 {
                let row = bits.trailing_zeros() as usize;
                used[row] += 1;
                if used[row] == limit {
                    full |= 1 << row;
                }
                bits &= bits - 1;
            }
        }
        for (out, row) in output.iter_mut().zip(routes.chunks_exact(top)) {
            for (rank, &id) in row.iter().enumerate() {
                if accepted[id as usize] {
                    *out |= 1 << rank;
                }
            }
        }
        for id in ids.drain(..) {
            visits[id] = 0;
            max_rank[id] = 0;
            accepted[id] = false;
        }
    }
    Some(masks)
}

fn gpu_cost(
    routed: &[u32],
    masks: &[u64],
    top: usize,
    experts: &[ExpertCost],
    state: &CacheState<'_>,
) -> Option<usize> {
    let mut entries = state.entries.to_vec();
    let mut used = entries.iter().map(|p| p.1).sum::<usize>();
    let mut copied = 0;
    let mut active = vec![0usize; experts.len()];
    let mut visit = |gpu: &[u32], epoch: usize| -> Option<()> {
        for &id in gpu {
            active[id as usize] = epoch;
        }
        for &id in gpu {
            let entry = if let Some(at) = entries.iter().position(|p| p.0 == id) {
                entries.remove(at)
            } else {
                let size = experts[id as usize].upload_bytes;
                let available = state.capacity.checked_sub(size)?;
                while used > available {
                    let victim = entries.iter().position(|p| active[p.0 as usize] != epoch)?;
                    used -= entries.remove(victim).1;
                }
                copied += size;
                used += size;
                (id, size)
            };
            entries.push(entry);
        }
        Some(())
    };
    let mut gpu = Vec::new();
    if let Some(limit) = state.expert_wave_pairs {
        let positions: Vec<_> = (0..routed.len())
            .filter(|p| masks[*p / top] & (1 << (*p % top)) == 0)
            .map(u32::try_from)
            .collect::<Result<_, _>>()
            .ok()?;
        let waves = super::expert_waves::plan_cached_selected(
            routed,
            &positions,
            experts.len(),
            state.capacity,
            limit,
            |id| {
                state
                    .entries
                    .iter()
                    .find(|e| e.0 as usize == id)
                    .map_or((false, experts[id].upload_bytes), |e| (true, e.1))
            },
        )
        .ok()?;
        for (wave_idx, wave) in waves.iter().enumerate() {
            gpu.extend(wave.pairs.iter().map(|&p| routed[p as usize]));
            visit(&gpu, wave_idx + 1)?;
            gpu.clear();
        }
    } else {
        for (wave_idx, start) in (0..masks.len()).step_by(state.wave_rows).enumerate() {
            let end = start.saturating_add(state.wave_rows).min(masks.len());
            for (row, &mask) in routed[start * top..end * top]
                .chunks_exact(top)
                .zip(&masks[start..end])
            {
                gpu.extend(
                    row.iter()
                        .enumerate()
                        .filter_map(|(rank, &id)| (mask & (1 << rank) == 0).then_some(id)),
                );
            }
            visit(&gpu, wave_idx + 1)?;
            gpu.clear();
        }
    }
    Some(copied)
}

pub fn choose(
    routed: &[u32],
    top: usize,
    limit: usize,
    width: usize,
    experts: &[ExpertCost],
    state: &CacheState<'_>,
    baseline: Vec<u64>,
) -> Option<Choice> {
    if !(2..=64).contains(&top)
        || limit == 0
        || limit >= top
        || !matches!(width, 1 | 2 | 4)
        || state.wave_rows == 0
        || baseline.len().checked_mul(top) != Some(routed.len())
        || routed.iter().any(|&id| id as usize >= experts.len())
        || state.entries.iter().any(|p| p.0 as usize >= experts.len())
    {
        return None;
    }
    let baseline_host = host_cost(routed, &baseline, top, width, experts);
    let baseline_gpu = gpu_cost(routed, &baseline, top, experts, state)?;
    if let Some(challenger) = group_ranks(routed, top, limit, width, experts) {
        let selected_host = host_cost(routed, &challenger, top, width, experts);
        if selected_host < baseline_host
            && let Some(selected_gpu) = gpu_cost(routed, &challenger, top, experts, state)
            && selected_gpu <= baseline_gpu
        {
            return Some(Choice {
                ranks: challenger,
                grouped: true,
                baseline_gpu,
                baseline_host,
                selected_gpu,
                selected_host,
            });
        }
    }
    Some(Choice {
        ranks: baseline,
        grouped: false,
        baseline_gpu,
        baseline_host,
        selected_gpu: baseline_gpu,
        selected_host: baseline_host,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cost(host_bytes: usize, upload_bytes: usize) -> ExpertCost {
        ExpertCost {
            host_bytes,
            upload_bytes,
            priority: Some(host_bytes),
        }
    }

    #[test]
    fn active_wave_protects_a_future_hit_and_evicts_its_actual_size() {
        let experts = [cost(4, 9), cost(4, 5), cost(8, 8), cost(1, 1)];
        let live = [(0, 4), (1, 5)];
        let state = CacheState {
            capacity: 12,
            wave_rows: 2,
            expert_wave_pairs: None,
            entries: &live,
        };
        // The cold load of 2 cannot evict 0, which the second row still needs.
        assert_eq!(
            gpu_cost(&[2, 3, 0, 3], &[2, 2], 2, &experts, &state),
            Some(8)
        );
        assert_eq!(
            gpu_cost(
                &[2, 3, 0, 3],
                &[2, 2],
                2,
                &experts,
                &CacheState {
                    wave_rows: 1,
                    ..state
                }
            ),
            Some(17)
        );
    }

    #[test]
    fn three_visits_take_two_tiles_and_the_seventeenth_row_starts_a_new_group() {
        let experts = [cost(10, 10), cost(2, 2)];
        let routes: Vec<u32> = (0..17).flat_map(|_| [0, 1]).collect();
        let mut masks = vec![0; 17];
        for i in [0, 1, 2, 16] {
            masks[i] = 1;
        }
        assert_eq!(host_cost(&routes, &masks, 2, 4, &experts), 30);
    }

    #[test]
    fn unsupported_sources_and_duplicate_routes_preserve_the_baseline() {
        let mut experts = [cost(4, 4), cost(2, 2), cost(1, 1)];
        experts[0].priority = None;
        assert_eq!(
            group_ranks(&[0, 1, 2, 0, 1, 2], 3, 1, 4, &experts),
            Some(vec![2, 2])
        );
        let state = CacheState {
            capacity: 12,
            wave_rows: 1,
            expert_wave_pairs: None,
            entries: &[],
        };
        let result = choose(&[1, 1, 2, 0, 1, 2], 3, 1, 4, &experts, &state, vec![2, 2]).unwrap();
        assert!(!result.grouped);
        assert_eq!(result.ranks, [2, 2]);
    }
}
