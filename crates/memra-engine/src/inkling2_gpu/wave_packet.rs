//! Place a cold wave's descriptors and original pair indices behind its weights.
#![cfg_attr(not(feature = "inkling-host-experts"), allow(dead_code))]
use super::{expert_product_groups, expert_waves::ExpertWave};
use std::collections::HashMap;

pub(super) struct Layout {
    pub descriptors: u64,
    pub indices: u64,
    pub end: usize,
    padding: usize,
}

impl Layout {
    pub fn new(base: u64, payload: usize, pairs: usize, capacity: usize) -> Option<Self> {
        if payload == 0 || pairs == 0 {
            return None;
        }
        let address = base.checked_add(payload as u64)?;
        let padding = (address.wrapping_neg() & 7) as usize;
        let descriptors = address.checked_add(padding as u64)?;
        let words = pairs.checked_mul(12 * size_of::<u64>())?;
        let indices = descriptors.checked_add(words as u64)?;
        let end = payload
            .checked_add(padding)?
            .checked_add(words)?
            .checked_add(pairs.checked_mul(size_of::<u32>())?)?;
        base.checked_add(end as u64)?;
        (end <= capacity).then_some(Self {
            descriptors,
            indices,
            end,
            padding,
        })
    }
}

pub(super) struct Packet {
    pub layout: Layout,
    pub groups: Vec<i32>,
    descriptors: Vec<u64>,
}

impl Packet {
    pub fn prepare(
        layout: Layout,
        wave: &ExpertWave,
        routed: &[u32],
        staged: &HashMap<u32, [u64; 12]>,
        grouped_tile: Option<usize>,
    ) -> Result<Option<Self>, &'static str> {
        // Mixed waves still resolve their retained and permanent descriptors on the ordinary path.
        let Ok(mut descriptors) = wave.descriptors(routed, |id, out| {
            *out = *staged.get(&id).ok_or(())?;
            Ok::<_, ()>(())
        }) else {
            return Ok(None);
        };
        let groups = embed_groups(wave, routed, &mut descriptors, grouped_tile)?;
        Ok(Some(Self {
            layout,
            groups,
            descriptors,
        }))
    }

    pub fn tail<'a>(&'a self, indices: &'a [u32]) -> [&'a [u8]; 3] {
        // The initialized primitive arrays have no padding. The gather copies their native
        // representation before returning, while these shared borrows are still live.
        let descriptors = unsafe {
            std::slice::from_raw_parts(
                self.descriptors.as_ptr().cast(),
                size_of_val(self.descriptors.as_slice()),
            )
        };
        let pairs =
            unsafe { std::slice::from_raw_parts(indices.as_ptr().cast(), size_of_val(indices)) };
        [&[0; 7][..self.layout.padding], descriptors, pairs]
    }
}

pub(super) fn embed_groups(
    wave: &ExpertWave,
    routed: &[u32],
    descriptors: &mut [u64],
    grouped_tile: Option<usize>,
) -> Result<Vec<i32>, &'static str> {
    let Some(tile) = grouped_tile else {
        return Ok(Vec::new());
    };
    wave.pairs
        .chunks(tile)
        .zip(descriptors.chunks_mut(tile * 12))
        .map(|(pairs, planes)| expert_product_groups::embed(routed, pairs, planes))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_fits_the_actual_bank_address_or_uses_the_separate_buffers() {
        let base = 0x1004;
        assert!(Layout::new(base, 8, 2, 211).is_none());
        let layout = Layout::new(base, 8, 2, 212).unwrap();
        assert_eq!(
            (layout.descriptors, layout.indices, layout.end),
            (0x1010, 0x10d0, 212)
        );
        assert!(Layout::new(u64::MAX - 3, 1, 1, 200).is_none());
        assert!(Layout::new(0, 1, usize::MAX, usize::MAX).is_none());
        assert!(Layout::new(0, 8, 0, 100).is_none());
        let wave = ExpertWave {
            uploads: vec![(2, 0)],
            pairs: vec![3, 1],
        };
        let ids = [0, 2, 0, 2];
        let staged = HashMap::from([(2, std::array::from_fn(|i| 90 + i as u64))]);
        let packet = Packet::prepare(layout, &wave, &ids, &staged, Some(2))
            .unwrap()
            .unwrap();
        let tail = packet.tail(&wave.pairs);
        assert_eq!(tail[0], [0; 4]);
        assert_eq!(tail[2], [3u32.to_ne_bytes(), 1u32.to_ne_bytes()].concat());
        assert_eq!(packet.groups, [1]);
        let packed: Vec<_> = tail[1]
            .chunks_exact(8)
            .map(|s| u64::from_ne_bytes(s.try_into().unwrap()))
            .collect();
        let mut expected = [staged[&2], staged[&2]].concat();
        expert_product_groups::embed(&ids, &wave.pairs, &mut expected).unwrap();
        assert_eq!(packed, expected);
        let layout = Layout::new(base, 8, 2, 212).unwrap();
        assert!(
            Packet::prepare(layout, &wave, &[0, 2, 0, 7], &staged, None)
                .unwrap()
                .is_none()
        );
    }
}
