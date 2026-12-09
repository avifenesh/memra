//! Lossless storage of published BF16 words, grouped in 256-value blocks.
//! The CUDA descriptor is a little-endian (u32 offset, u16 count, u8 base, u8 raw).

const WORDS: usize = 256;
const RAW_BYTES: usize = WORDS * 2;
const PACKED_BYTES: usize = WORDS + WORDS / 2;

pub(super) struct Encoded {
    pub(super) data: Vec<u8>,
    pub(super) descriptors: Vec<u64>,
}

fn exponent(low: u8, high: u8) -> u8 {
    (high << 1) | (low >> 7)
}

pub(super) fn encode(bytes: &[u8], inputs: usize) -> Option<Encoded> {
    if inputs == 0
        || !inputs.is_multiple_of(16)
        || bytes.is_empty()
        || !bytes.len().is_multiple_of(RAW_BYTES)
        || bytes.len() > u32::MAX as usize
    {
        return None;
    }
    let mut descriptors = Vec::with_capacity(bytes.len() / RAW_BYTES);
    let mut length = 0usize;
    for block in bytes.chunks_exact(RAW_BYTES) {
        let (mut low, mut high) = (u8::MAX, u8::MIN);
        for value in block.chunks_exact(2) {
            let exp = exponent(value[0], value[1]);
            low = low.min(exp);
            high = high.max(exp);
        }
        let raw = high - low > 15;
        descriptors.push(
            length as u64 | (WORDS as u64) << 32 | u64::from(low) << 48 | u64::from(raw) << 56,
        );
        length += if raw { RAW_BYTES } else { PACKED_BYTES };
    }
    // Each CUDA allocation is aligned separately. Keep the flat table if packing only adds overhead.
    if length.next_multiple_of(256) + (descriptors.len() * 8).next_multiple_of(256) >= bytes.len() {
        return None;
    }
    let mut data = Vec::with_capacity(length);
    for (block, &descriptor) in bytes.chunks_exact(RAW_BYTES).zip(&descriptors) {
        if descriptor >> 56 != 0 {
            data.extend_from_slice(block);
            continue;
        }
        let base = (descriptor >> 48) as u8;
        for v in block.chunks_exact(2) {
            data.push((v[1] & 128) | (v[0] & 127));
        }
        for pair in block.chunks_exact(4) {
            let a = exponent(pair[0], pair[1]) - base;
            let b = exponent(pair[2], pair[3]) - base;
            data.push(a | (b << 4));
        }
    }
    Some(Encoded { data, descriptors })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_all_bf16_patterns_including_mixed_raw_blocks() {
        let mut words: Vec<u16> = (0..=u16::MAX).collect();
        words.extend((0..WORDS).map(|v| if v % 2 == 0 { 0x7fc1 } else { 0x8000 }));
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let encoded = encode(&bytes, 256).unwrap();
        assert_eq!(encoded.descriptors.last().unwrap() >> 56, 1);
        for (index, expected) in words.into_iter().enumerate() {
            let d = encoded.descriptors[index / WORDS];
            let base = d as u32 as usize;
            let lane = index % WORDS;
            let restored = if d >> 56 != 0 {
                u16::from_le_bytes(
                    encoded.data[base + 2 * lane..base + 2 * lane + 2]
                        .try_into()
                        .unwrap(),
                )
            } else {
                let sign_fraction = encoded.data[base + lane];
                let nibble = (encoded.data[base + WORDS + lane / 2] >> ((lane % 2) * 4)) & 15;
                (u16::from(sign_fraction & 128) << 8)
                    | (u16::from(((d >> 48) as u8) + nibble) << 7)
                    | u16::from(sign_fraction & 127)
            };
            assert_eq!(restored, expected);
        }
    }

    #[test]
    fn uses_flat_storage_for_ineligible_or_unprofitable_buffers() {
        assert!(encode(&[], 256).is_none());
        assert!(encode(&[0; 514], 256).is_none());
        assert!(encode(&[0; 2048], 17).is_none());
        assert!(encode(&[0; 512], 256).is_none());
        let bytes: Vec<_> = [0u16, 0xfff0]
            .into_iter()
            .cycle()
            .take(2048)
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert!(encode(&bytes, 256).is_none());
    }
}
