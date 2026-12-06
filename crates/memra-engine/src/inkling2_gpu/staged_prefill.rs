//! Plan host expert uploads within one layer's prefill chunk.
//! A slot lives until its queued kernels finish on the same CUDA stream.

#[derive(Debug)]
pub struct StagedGroup {
    pub first_row: usize,
    pub row_count: usize,
    pub uploads: Vec<(u32, usize)>,
    /// One slot per routed pair. `None` addresses a permanently resident expert.
    pub pair_slots: Vec<Option<usize>>,
}

struct GroupMembers {
    first: usize,
    count: usize,
    experts: Vec<u32>,
    next_use: Vec<usize>,
}

pub fn plan(
    routed: &[u32],
    top: usize,
    host_sizes: &[usize],
    slots: usize,
    max_rows: usize,
) -> Result<Vec<StagedGroup>, &'static str> {
    if top == 0 || max_rows == 0 || !routed.len().is_multiple_of(top) {
        return Err("invalid routed prefill geometry");
    }
    let mut groups = Vec::new();
    let mut seen = vec![false; host_sizes.len()];
    let mut first = 0;
    let rows = routed.len() / top;
    while first < rows {
        let mut experts = Vec::new();
        let mut count = 0;
        for row in routed[first * top..].chunks_exact(top).take(max_rows) {
            let before = experts.len();
            for &id in row {
                let index = id as usize;
                if *host_sizes.get(index).ok_or("routed expert out of range")? != 0 && !seen[index]
                {
                    seen[index] = true;
                    experts.push(id);
                }
            }
            if experts.len() > slots {
                for id in experts.drain(before..) {
                    seen[id as usize] = false;
                }
                break;
            }
            count += 1;
        }
        if count == 0 {
            return Err("shared upload slab cannot hold one routed row");
        }
        for &id in &experts {
            seen[id as usize] = false;
        }
        groups.push(GroupMembers {
            first,
            count,
            next_use: vec![usize::MAX; experts.len()],
            experts,
        });
        first += count;
    }
    // Next-use information is already available from the router for the whole chunk.
    // Retain experts with the earliest future use when a new group needs a slot.
    let mut next = vec![usize::MAX; host_sizes.len()];
    for (number, group) in groups.iter_mut().enumerate().rev() {
        for (&id, future) in group.experts.iter().zip(&mut group.next_use) {
            *future = std::mem::replace(&mut next[id as usize], number);
        }
    }
    let mut slot_of = vec![None; host_sizes.len()];
    let mut owner: Vec<Option<u32>> = vec![None; slots.min(host_sizes.len())];
    let mut result = Vec::with_capacity(groups.len());
    for group in groups {
        for &id in &group.experts {
            seen[id as usize] = true;
        }
        let mut uploads = Vec::new();
        for (&id, &future) in group.experts.iter().zip(&group.next_use) {
            let index = id as usize;
            if slot_of[index].is_none() {
                let slot = owner
                    .iter()
                    .position(Option::is_none)
                    .or_else(|| {
                        owner
                            .iter()
                            .enumerate()
                            .filter_map(|(i, old)| {
                                let old = (*old)? as usize;
                                (!seen[old]).then_some((next[old], i))
                            })
                            .max()
                            .map(|(_, i)| i)
                    })
                    .ok_or("no evictable shared expert slot")?;
                if let Some(old) = owner[slot].replace(id) {
                    slot_of[old as usize] = None;
                }
                slot_of[index] = Some(slot);
                uploads.push((id, slot));
            }
            next[index] = future;
        }
        let end = (group.first + group.count) * top;
        let pair_slots = routed[group.first * top..end]
            .iter()
            .map(|&id| slot_of[id as usize])
            .collect();
        for id in group.experts {
            seen[id as usize] = false;
        }
        result.push(StagedGroup {
            first_row: group.first,
            row_count: group.count,
            uploads,
            pair_slots,
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_every_pair_across_evictions_and_shared_rows() {
        let routes = [0, 1, 1, 2, 3, 2, 0, 3, 1, 3, 2, 1];
        let groups = plan(&routes, 2, &[0, 16, 8, 16], 2, 3).unwrap();
        let mut owner = [None; 2];
        let mut next_row = 0;
        let mut loads = Vec::new();
        for group in groups {
            assert_eq!(group.first_row, next_row);
            next_row += group.row_count;
            for (id, slot) in group.uploads {
                assert_ne!(owner[slot], Some(id));
                owner[slot] = Some(id);
                loads.push(id);
            }
            for (p, slot) in group.pair_slots.iter().enumerate() {
                let id = routes[group.first_row * 2 + p];
                assert_eq!(slot.map(|i| owner[i].unwrap()), (id != 0).then_some(id));
            }
        }
        assert_eq!(next_row, 6);
        assert_eq!(loads, [1, 2, 3, 1, 2]);
    }

    #[test]
    fn rejects_bad_routes_and_splits_at_kernel_limit() {
        assert!(plan(&[2], 1, &[8, 8], 1, 2).is_err());
        assert!(plan(&[0, 1], 2, &[8, 8], 1, 2).is_err());
        assert!(plan(&[0], 2, &[8], 1, 2).is_err());
        let ready = plan(&[0, 0, 0], 1, &[0], 0, 2).unwrap();
        assert_eq!(
            ready.iter().map(|g| g.row_count).collect::<Vec<_>>(),
            [2, 1]
        );
        assert!(ready.iter().all(|g| g.uploads.is_empty()));
    }
}
