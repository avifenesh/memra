//! Bound each host call while keeping visits to the same physical expert together.
// Each slot is an original token/rank position; reordering never changes reduction order.
pub(super) fn by_expert(
    ranks: &[Vec<usize>],
    routed: &[u32],
    top: usize,
    experts: usize,
    capacity: usize,
) -> Result<Vec<Vec<usize>>, &'static str> {
    if !(1..=128).contains(&capacity) || top == 0 {
        return Err("invalid host expert batch geometry");
    }
    let pair_count = ranks
        .len()
        .checked_mul(top)
        .ok_or("host pair count overflow")?;
    let routed = routed
        .get(..pair_count)
        .ok_or("missing host expert routes")?;
    let mut slots = vec![Vec::new(); experts];
    for (row, selected) in ranks.iter().enumerate() {
        if selected.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("host ranks must be distinct and ordered");
        }
        for &rank in selected {
            if rank >= top {
                return Err("host rank exceeds router width");
            }
            let pair = row * top + rank;
            slots
                .get_mut(routed[pair] as usize)
                .ok_or("host expert outside bank")?
                .push(pair);
        }
    }
    let mut batches = Vec::new();
    let mut current = Vec::new();
    for pairs in &slots {
        for visit in pairs.chunks(capacity) {
            if visit.len() > capacity - current.len() {
                batches.push(std::mem::take(&mut current));
            }
            current.extend_from_slice(visit);
        }
    }
    if !current.is_empty() {
        batches.push(current);
    }
    Ok(batches)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packs_sparse_rows_and_never_loses_original_rank_slots() {
        let ranks = vec![vec![1, 3], vec![], vec![0, 2], vec![1]];
        let routes = [4, 2, 3, 0, 9, 9, 9, 9, 2, 1, 0, 1, 2, 2, 3, 4];
        assert_eq!(
            by_expert(&ranks, &routes, 4, 5, 3).unwrap(),
            [vec![3, 10], vec![1, 8, 13]]
        );
        assert!(by_expert(&ranks, &routes, 4, 2, 3).is_err());
    }
    #[test]
    fn handles_empty_rows_and_groups_larger_than_one_call() {
        let ranks = vec![vec![0]; 9];
        let routes = [0; 9];
        assert_eq!(
            by_expert(&ranks, &routes, 1, 1, 4).unwrap(),
            [vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8]]
        );
        assert!(by_expert(&[vec![0, 0]], &[0, 0], 2, 1, 4).is_err());
        assert!(by_expert(&[vec![2]], &[0, 0], 2, 1, 4).is_err());
        assert_eq!(
            by_expert(&[vec![]], &[0], 1, 1, 4).unwrap(),
            Vec::<Vec<usize>>::new()
        );
        assert_eq!(
            by_expert(&[vec![1]], &[1, 0, 99], 2, 1, 4).unwrap(),
            [vec![1]]
        );
        assert!(by_expert(&[vec![1]], &[0], 2, 1, 4).is_err());
    }
}
