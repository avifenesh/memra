//! Keep early payloads in the first half of the slab through the complete layer.

pub(super) fn uploads(
    ids: &[u32],
    host_sizes: &[usize],
    bank: usize,
    resident: impl Fn(u32) -> bool,
) -> Result<Vec<(u32, usize, usize)>, &'static str> {
    let mut writes = Vec::new();
    let mut end = 0usize;
    for &id in ids {
        let size = *host_sizes.get(id as usize).ok_or("invalid early expert")?;
        if size == 0 || resident(id) || writes.iter().any(|&(prev, _, _)| prev == id) {
            continue;
        }
        let start = end
            .checked_next_multiple_of(4)
            .ok_or("quartet alignment overflow")?;
        if start > bank || size > bank - start {
            break;
        }
        writes.push((id, start, size));
        end = start + size;
    }
    Ok(writes)
}

pub(super) fn relocate(
    mut planes: [u64; 12],
    source: u64,
    target: u64,
    size: usize,
) -> Result<[u64; 12], &'static str> {
    for plane in planes.chunks_exact_mut(4) {
        for address in &mut plane[..3] {
            let offset = address
                .checked_sub(source)
                .filter(|&v| v < size as u64)
                .ok_or("quartet descriptor outside uploaded payload")?;
            *address = target
                .checked_add(offset)
                .ok_or("quartet target overflow")?;
        }
    }
    Ok(planes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_bank_filters_resident_and_duplicate_routes_and_keeps_alignment() {
        let sizes = [0, 5, 6, 7, 8];
        let ids = [0, 1, 1, 2, 3, 4];
        assert_eq!(
            uploads(&ids, &sizes, 16, |i| i == 2).unwrap(),
            [(1, 0, 5), (3, 8, 7)]
        );
        assert_eq!(uploads(&ids, &sizes, 4, |_| false).unwrap(), []);
        assert!(uploads(&[5], &sizes, 64, |_| false).is_err());
    }

    #[test]
    fn promotion_relocates_nine_pointers_preserving_all_three_quant_widths() {
        let planes = [16, 24, 32, 3, 40, 48, 56, 4, 64, 72, 80, 2];
        let rebased = relocate(planes, 16, 700, 68).unwrap();
        assert_eq!(
            rebased,
            [700, 708, 716, 3, 724, 732, 740, 4, 748, 756, 764, 2]
        );
        assert!(relocate(planes, 17, 700, 68).is_err());
        assert!(relocate(planes, 16, 700, 64).is_err());
        assert!(relocate(planes, 16, u64::MAX, 68).is_err());
    }
}
