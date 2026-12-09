//! Reference decode for GGML's 256-weight IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS blocks.

use super::iq_grids::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3XXS_GRID};
use super::{fp16_to_f32, rd_u16};

fn blocks<'a, const BYTES: usize>(
    raw: &'a [u8],
    out: &'a mut [f32],
) -> impl Iterator<Item = (&'a [u8; BYTES], &'a mut [f32; 256])> {
    let (rows, tail) = out.as_chunks_mut::<256>();
    assert!(tail.is_empty(), "partial IQ output block");
    // Callers may pass a view of a tensor and ask for its first n elements.
    let (packed, _) = raw[..rows.len() * BYTES].as_chunks::<BYTES>();
    packed.iter().zip(rows)
}

fn write_grid(out: &mut [f32], grid: &[u8], signs: u8, scale: f32) {
    for (lane, (value, &magnitude)) in out.iter_mut().zip(grid).enumerate() {
        let weight = scale * f32::from(magnitude);
        *value = if signs & (1 << lane) == 0 {
            weight
        } else {
            -weight
        };
    }
}

/// IQ encodes seven literal sign bits and reconstructs the eighth with even parity.
fn even_parity_signs(low: u8) -> u8 {
    low | ((low.count_ones() as u8 & 1) << 7)
}

pub(super) fn iq2_xxs(raw: &[u8], out: &mut [f32]) {
    for (block, row) in blocks::<66>(raw, out) {
        let delta = fp16_to_f32(rd_u16(block, 0));
        for (codes, group) in block[2..].chunks_exact(8).zip(row.chunks_exact_mut(32)) {
            let packed = u32::from_le_bytes(codes[4..8].try_into().unwrap());
            let scale = delta * (0.5 + (packed >> 28) as f32) * 0.25;
            for (i, lanes) in group.chunks_exact_mut(8).enumerate() {
                let grid = IQ2XXS_GRID[usize::from(codes[i])].to_le_bytes();
                write_grid(
                    lanes,
                    &grid,
                    even_parity_signs(((packed >> (7 * i)) & 127) as u8),
                    scale,
                );
            }
        }
    }
}

pub(super) fn iq2_xs(raw: &[u8], out: &mut [f32]) {
    for (block, row) in blocks::<74>(raw, out) {
        let delta = fp16_to_f32(rd_u16(block, 0));
        let codes = block[2..66].chunks_exact(8);
        for ((codes, &scales), group) in codes.zip(&block[66..74]).zip(row.chunks_exact_mut(32)) {
            for (i, lanes) in group.chunks_exact_mut(8).enumerate() {
                let packed = rd_u16(codes, 2 * i);
                let grid = IQ2XS_GRID[usize::from(packed & 511)].to_le_bytes();
                let signs = even_parity_signs((packed >> 9) as u8);
                let nibble = (scales >> (4 * (i / 2))) & 15;
                let scale = delta * (0.5 + f32::from(nibble)) * 0.25;
                write_grid(lanes, &grid, signs, scale);
            }
        }
    }
}

pub(super) fn iq2_s(raw: &[u8], out: &mut [f32]) {
    for (block, row) in blocks::<82>(raw, out) {
        let delta = fp16_to_f32(rd_u16(block, 0));
        let codes = &block[2..34];
        let signs = &block[34..66];
        let high_codes = &block[66..74];
        let scales = &block[74..82];
        for (group_index, group) in row.chunks_exact_mut(32).enumerate() {
            for (i, lanes) in group.chunks_exact_mut(8).enumerate() {
                let index = 4 * group_index + i;
                let high = (high_codes[group_index] >> (2 * i)) & 3;
                let code = usize::from(codes[index]) | (usize::from(high) << 8);
                let nibble = (scales[group_index] >> (4 * (i / 2))) & 15;
                let scale = delta * (0.5 + f32::from(nibble)) * 0.25;
                write_grid(lanes, &IQ2S_GRID[code].to_le_bytes(), signs[index], scale);
            }
        }
    }
}

pub(super) fn iq3_xxs(raw: &[u8], out: &mut [f32]) {
    for (block, row) in blocks::<98>(raw, out) {
        let delta = fp16_to_f32(rd_u16(block, 0));
        let codes = block[2..66].chunks_exact(8);
        let packed_groups = block[66..98].chunks_exact(4);
        for ((codes, packed), group) in codes.zip(packed_groups).zip(row.chunks_exact_mut(32)) {
            let packed = u32::from_le_bytes(packed.try_into().unwrap());
            let scale = delta * (0.5 + (packed >> 28) as f32) * 0.5;
            for (i, lanes) in group.chunks_exact_mut(8).enumerate() {
                let signs = even_parity_signs(((packed >> (7 * i)) & 127) as u8);
                let first = IQ3XXS_GRID[usize::from(codes[2 * i])].to_le_bytes();
                let second = IQ3XXS_GRID[usize::from(codes[2 * i + 1])].to_le_bytes();
                write_grid(&mut lanes[..4], &first, signs, scale);
                write_grid(&mut lanes[4..], &second, signs >> 4, scale);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{GgmlType, dequant::dequantize};

    #[test]
    fn iq2_xs_matches_ggml_on_all_grid_entries() {
        let mut packed = Vec::new();
        for block in 0u16..16 {
            packed.extend_from_slice(&(0x3400 + 37 * block).to_le_bytes());
            for word in 0..32 {
                let grid = 32 * block + word;
                let signs = (17 * grid + block) % 128;
                packed.extend_from_slice(&(grid | (signs << 9)).to_le_bytes());
            }
            for group in 0..8 {
                let low = ((block + group) % 16) as u8;
                packed.push(low | ((15 - low) << 4));
            }
        }
        // Ordered hash of the f32 bit patterns from ggml b12774 dequantize_row_iq2_xs.
        let decoded = dequantize(GgmlType::IQ2_XS, &packed, 4096);
        let fingerprint = decoded.iter().fold(0xcbf29ce484222325u64, |hash, value| {
            (hash ^ u64::from(value.to_bits())).wrapping_mul(0x100000001b3)
        });
        assert_eq!(fingerprint, 0x8c9f5d99576fa931);
    }
}
