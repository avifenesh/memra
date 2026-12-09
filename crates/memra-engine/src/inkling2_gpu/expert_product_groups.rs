use std::sync::atomic::{AtomicUsize, Ordering};

/// Rows per product group. Four for the exact CUDA-core kernels; the tensor-core
/// prefill kernel takes whole expert runs (up to the 16-bit field).
static MAX_GROUP_ROWS: AtomicUsize = AtomicUsize::new(4);

pub(super) fn set_max_group_rows(rows: usize) {
    MAX_GROUP_ROWS.store(rows.clamp(1, 1 << 16), Ordering::Relaxed);
}

/// Consecutive positions in one projection subtile that use the same expert.
/// Bits 0–15 store the first position. Bits 16–31 store the row count minus one.
pub(super) fn encode(routed: &[u32], pairs: &[u32]) -> Result<Vec<u32>, &'static str> {
    if pairs.len() > u16::MAX as usize {
        return Err("too many expert product rows");
    }
    let mut groups = Vec::with_capacity(pairs.len());
    let mut previous = None;
    let mut count = 0;
    let cap = MAX_GROUP_ROWS.load(Ordering::Relaxed);
    for (row, &pair) in pairs.iter().enumerate() {
        let &expert = routed
            .get(pair as usize)
            .ok_or("invalid expert product pair")?;
        if previous == Some(expert) && count < cap {
            *groups.last_mut().unwrap() += 1 << 16;
            count += 1;
        } else {
            groups.push(row as u32);
            previous = Some(expert);
            count = 1;
        }
    }
    Ok(groups)
}

/// One row contains gate, up and down plane descriptors of four u64 words each.
/// CUDA reads the group map from the unused high half of the gate plane's bits word.
pub(super) fn embed(
    routed: &[u32],
    pairs: &[u32],
    descriptors: &mut [u64],
) -> Result<i32, &'static str> {
    if descriptors.len() != pairs.len() * 12 {
        return Err("expert product descriptor length mismatch");
    }
    let groups = encode(routed, pairs)?;
    if groups.len() == pairs.len() {
        return Ok(0);
    }
    let count = groups.len() as i32;
    for (word, descriptor) in groups.into_iter().zip(descriptors.chunks_exact_mut(12)) {
        descriptor[3] = (descriptor[3] & u32::MAX as u64) | ((word as u64) << 32);
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::{embed, encode};

    #[test]
    fn embeds_only_group_words_and_preserves_plane_bits_and_pointers() {
        let ids = [9, 9, 7, 9];
        let mut desc = vec![3; 48];
        assert_eq!(embed(&ids, &[0, 1, 3, 2], &mut desc), Ok(2));
        assert_eq!(desc[3], ((2u64 << 16) << 32) | 3);
        assert_eq!(desc[15], (3u64 << 32) | 3);
        assert!(
            desc.iter()
                .enumerate()
                .all(|(i, &v)| i == 3 || i == 15 || v == 3)
        );
        assert_eq!(embed(&ids, &[0, 2], &mut desc[..24]), Ok(0));
        assert!(embed(&ids, &[0], &mut desc).is_err());
    }

    #[test]
    fn packs_contiguous_equal_experts_and_preserves_gather_order() {
        let ids = [1, 2, 1, 1, 1, 2, 1, 3, 4, 4];
        let pairs = [6, 0, 4, 2, 3, 5, 1, 7, 9, 8];
        assert_eq!(
            encode(&ids, &pairs),
            Ok(vec![3 << 16, 4, (1 << 16) | 5, 7, (1 << 16) | 8])
        );
        assert_eq!(encode(&ids, &pairs[3..6]), Ok(vec![1 << 16, 2]));
        assert_eq!(encode(&ids, &[]), Ok(vec![]));
        assert!(encode(&ids, &[10]).is_err());
    }
}
