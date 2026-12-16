//! CPU oracle for EXL3 projections using the MCG and MUL1 codebooks.
//! The stored trellis represents a matrix in a rotated basis. Input and output
//! scales and both 128-wide Hadamard transforms are part of a projection.

use crate::dequant::fp16_to_f32;
use crate::nvfp4_repack::f32_to_f16_bits;
use std::sync::OnceLock;

pub const MCG_MULTIPLIER: u32 = 0xcbac1fed;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Codebook {
    Mcg,
    Mul1,
}

impl Codebook {
    pub fn marker(self) -> (&'static str, u32) {
        match self {
            Self::Mcg => ("mcg", MCG_MULTIPLIER),
            Self::Mul1 => ("mul1", 0x83dcd12d),
        }
    }

    fn table(self) -> &'static [u16] {
        static MCG: OnceLock<Box<[u16]>> = OnceLock::new();
        static MUL1: OnceLock<Box<[u16]>> = OnceLock::new();
        let cache = match self {
            Self::Mcg => &MCG,
            Self::Mul1 => &MUL1,
        };
        let (_, multiplier) = self.marker();
        cache.get_or_init(|| {
            (0..=u16::MAX)
                .map(|index| {
                    let hash = u32::from(index).wrapping_mul(multiplier);
                    let value = match self {
                        Self::Mcg => {
                            let pair = (hash & 0x8fff8fff) ^ 0x3b603b60;
                            fp16_to_f32(pair as u16) + fp16_to_f32((pair >> 16) as u16)
                        }
                        Self::Mul1 => {
                            let byte_sum: u16 = hash.to_le_bytes().into_iter().map(u16::from).sum();
                            let h = f32::from(1024 + byte_sum);
                            h.mul_add(fp16_to_f32(0x1eee), fp16_to_f32(0xc931))
                        }
                    };
                    f32_to_f16_bits(value)
                })
                .collect()
        })
    }
}

/// Decode one 16×16 tile to row-major binary16 bits, before rotations and scaling.
pub fn decode_mcg_tile(packed: &[u8], bits: usize) -> Result<[u16; 256], &'static str> {
    decode_tile(Codebook::Mcg, packed, bits)
}

pub fn decode_tile(
    codebook: Codebook,
    packed: &[u8],
    bits: usize,
) -> Result<[u16; 256], &'static str> {
    if !(1..=8).contains(&bits) || packed.len() != 32 * bits {
        return Err("EXL3 tile requires exactly 32 bytes per integer bit/weight (1..8)");
    }
    decode_tile_rate2(codebook, packed, 2 * bits)
}

/// Twice the bitrate, so half steps have an exact integer representation.
pub fn decode_tile_rate2(
    codebook: Codebook,
    packed: &[u8],
    rate2: usize,
) -> Result<[u16; 256], &'static str> {
    if !(2..=16).contains(&rate2) || packed.len() != 16 * rate2 {
        return Err("EXL3 tile size disagrees with twice the bitrate");
    }
    let word = |index: usize| {
        let offset = 4 * (index % (packed.len() / 4));
        u32::from_le_bytes(packed[offset..offset + 4].try_into().unwrap())
    };
    let table = codebook.table();
    let ring_bits = 128 * rate2;
    let mut result = [0; 256];
    for position in 0..256 {
        // Each codeword ends at this position's newly appended bits and wraps
        // across the last word of the tile for the first positions.
        let start = ((position + 1) * rate2 / 2 + ring_bits - 16) % ring_bits;
        let pair = (u64::from(word(start / 32)) << 32) | u64::from(word(start / 32 + 1));
        let index = (pair >> (48 - start % 32)) as u16;
        let thread = position / 8;
        let lane = position % 8;
        let row = (thread % 4) * 2 + (lane & 1) + (lane & 2) * 4;
        let col = thread / 4 + (lane & 4) * 2;
        result[row * 16 + col] = table[usize::from(index)];
    }
    Ok(result)
}

/// Decode a little-endian MUL1 row ring. Its symbol order differs from the
/// MSB-first linear tiles. The last two symbols seed the wrapped state.
pub fn decode_embedding_ring(raw: &[u8], bits: usize, out: &mut [f32]) -> Result<(), &'static str> {
    if !matches!(bits, 6 | 8)
        || out.len() < 4
        || !out.len().is_multiple_of(8)
        || raw.len() != 2 + out.len() * bits / 8
    {
        return Err("invalid EXL3 embedding ring");
    }
    let scale = fp16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
    let stream = &raw[2..];
    let symbol = |i: usize| {
        let b = i * bits;
        let j = b / 8;
        let word = u16::from(stream[j]) | (u16::from(stream.get(j + 1).copied().unwrap_or(0)) << 8);
        (word >> (b % 8)) & ((1 << bits) - 1)
    };
    let table = Codebook::Mul1.table();
    let mut state = (symbol(out.len() - 2) << bits) | symbol(out.len() - 1);
    for (i, v) in out.iter_mut().enumerate() {
        state = (state << bits) | symbol(i);
        *v = fp16_to_f32(table[state as usize]) * scale;
    }
    Ok(())
}

/// Unnormalized Sylvester transform. Apply the normalization once after both
/// axes for a matrix, or after the single rotation for a token embedding.
pub fn butterfly(x: &mut [f32]) {
    debug_assert!(x.len().is_power_of_two());
    let mut step = 1;
    while step < x.len() {
        for pair in x.chunks_exact_mut(2 * step) {
            let (left, right) = pair.split_at_mut(step);
            for (a, b) in left.iter_mut().zip(right) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        step *= 2;
    }
}

/// Reconstruct the linear map in HF [out, in] order. Each output block is
/// independent, so peak scratch stays at one 128x128 block per worker.
pub fn reconstruct_mul1(
    raw: &[u8],
    rate2: usize,
    su: &[f32],
    sv: &[f32],
) -> Result<Vec<f32>, &'static str> {
    let (k, n) = (su.len(), sv.len());
    if k == 0
        || n == 0
        || k % 128 != 0
        || n % 128 != 0
        || !(2..=16).contains(&rate2)
        || k.checked_mul(n).and_then(|a| (a / 16).checked_mul(rate2)) != Some(raw.len())
    {
        return Err("invalid EXL3 reconstruction geometry");
    }
    let mut result = vec![0.; n * k];
    let stride = rate2 * 16;
    let workers = std::thread::available_parallelism()
        .map_or(1, |v| v.get())
        .min(8);
    let step = (n / 128).div_ceil(workers) * 128;
    std::thread::scope(|scope| {
        for (batch, rows) in result.chunks_mut(step * k).enumerate() {
            scope.spawn(move || {
                let mut block = [0f32; 128 * 128];
                for (chunk, dest) in rows.chunks_exact_mut(128 * k).enumerate() {
                    let j = batch * step + chunk * 128;
                    for i in (0..k).step_by(128) {
                        for a in 0..8 {
                            for b in 0..8 {
                                let p = ((i / 16 + a) * (n / 16) + j / 16 + b) * stride;
                                let tile =
                                    decode_tile_rate2(Codebook::Mul1, &raw[p..p + stride], rate2)
                                        .unwrap();
                                for r in 0..16 {
                                    for c in 0..16 {
                                        block[(16 * a + r) * 128 + 16 * b + c] =
                                            fp16_to_f32(tile[r * 16 + c]);
                                    }
                                }
                            }
                        }
                        for row in block.chunks_exact_mut(128) {
                            butterfly(row);
                        }
                        for col in 0..128 {
                            let row = &mut dest[col * k + i..col * k + i + 128];
                            for r in 0..128 {
                                row[r] = block[r * 128 + col];
                            }
                            butterfly(row);
                            for r in 0..128 {
                                row[r] *= su[i + r] * (sv[j + col] / 128.);
                            }
                        }
                    }
                }
            });
        }
    });
    Ok(result)
}

fn hadamard_128(values: &mut [f64]) {
    for block in values.chunks_exact_mut(128) {
        for shift in 0..7 {
            let stride = 1 << shift;
            for pair in block.chunks_exact_mut(2 * stride) {
                let (left, right) = pair.split_at_mut(stride);
                for (a, b) in left.iter_mut().zip(right) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
        }
        for value in block {
            *value /= 128_f64.sqrt();
        }
    }
}

/// Reference `x @ W` for a bias-free EXL3 projection with explicit FP16 SUH/SVH.
/// Accumulate in f64 so GPU rewrites can measure their own rounding error.
pub fn project_mcg(
    packed: &[u8],
    bits: usize,
    input_scale: &[u16],
    output_scale: &[u16],
    x: &[f64],
) -> Result<Vec<f64>, &'static str> {
    project(Codebook::Mcg, packed, bits, input_scale, output_scale, x)
}

pub fn project(
    codebook: Codebook,
    packed: &[u8],
    bits: usize,
    input_scale: &[u16],
    output_scale: &[u16],
    x: &[f64],
) -> Result<Vec<f64>, &'static str> {
    let k = input_scale.len();
    let n = output_scale.len();
    if k != x.len() || k == 0 || n == 0 || !k.is_multiple_of(128) || !n.is_multiple_of(128) {
        return Err("EXL3 projection requires matching input and 128-aligned scale vectors");
    }
    if !(1..=8).contains(&bits)
        || (k / 16)
            .checked_mul(n / 16)
            .and_then(|tiles| tiles.checked_mul(32 * bits))
            != Some(packed.len())
    {
        return Err("EXL3 trellis length disagrees with projection dimensions or bitrate");
    }
    let mut rotated: Vec<f64> = x
        .iter()
        .zip(input_scale)
        .map(|(&v, &s)| v * f64::from(fp16_to_f32(s)))
        .collect();
    hadamard_128(&mut rotated);
    let mut y = vec![0.0; n];
    for (tile, data) in packed.chunks_exact(32 * bits).enumerate() {
        let x_offset = tile / (n / 16) * 16;
        let y_offset = tile % (n / 16) * 16;
        let weights = decode_tile(codebook, data, bits)?;
        for (row, &input) in weights.chunks_exact(16).zip(&rotated[x_offset..]) {
            for (value, &weight) in y[y_offset..y_offset + 16].iter_mut().zip(row) {
                *value += input * f64::from(fp16_to_f32(weight));
            }
        }
    }
    hadamard_128(&mut y);
    for (value, &scale) in y.iter_mut().zip(output_scale) {
        *value *= f64::from(fp16_to_f32(scale));
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mul1_alternating_steps_match_independent_trellis_oracle() {
        // exllamav3 tests/testlib/trellis.py dequant_rotated, 3.5/4/5/8 bpw
        for (rate, expected) in [
            (7, 0x4fea13ad73a1f2bc),
            (8, 0xc6924c0d3013c697),
            (10, 0x32eafa176749adc3),
            (16, 0xe8ac1ab767621de8),
        ] {
            let data: Vec<_> = (0..16 * rate).map(|i| (197 * i + 7) as u8).collect();
            assert_eq!(
                fingerprint(&decode_tile_rate2(Codebook::Mul1, &data, rate).unwrap()),
                expected
            );
        }
    }

    #[test]
    fn row_rings_match_ngram_codec_across_wrap_and_word_boundaries() {
        // ExLlamaV3 ngram_codec.dequant_rows: scale 0.5, embedding signs +1.
        for (bits, dim, expected) in [
            (
                6,
                256,
                [
                    -0.6234865,
                    -0.49504519,
                    0.18165874,
                    0.5630355,
                    -0.14915276,
                    0.31050777,
                ],
            ),
            (
                8,
                128,
                [
                    0.8515625,
                    -0.34594727,
                    -0.068603516,
                    0.2866211,
                    0.07354736,
                    -0.9248047,
                ],
            ),
        ] {
            let mut raw = 0x3800u16.to_le_bytes().to_vec();
            for i in 0..dim * bits / 16 {
                raw.extend_from_slice(&((3927 * i + 1123 + 32768) as u16).to_le_bytes());
            }
            let mut y = vec![0.; dim];
            decode_embedding_ring(&raw, bits, &mut y).unwrap();
            if bits == 6 {
                butterfly(&mut y);
                for v in &mut y {
                    *v /= 16.;
                }
            }
            for (i, v) in [0, 1, 7, 33, 63, dim - 1].into_iter().zip(expected) {
                assert!(
                    (y[i] - v).abs() < 1e-6,
                    "K={bits} index {i}: {} vs {v}",
                    y[i]
                );
            }
            assert!(decode_embedding_ring(&raw[2..], bits, &mut y).is_err());
        }
    }

    #[test]
    fn dense_reconstruction_matches_rectangular_f64_matvec() {
        let data: Vec<u8> = (0..128 * 256).map(|i| (i * 173 + i / 17) as u8).collect();
        let su: Vec<u16> = (0..128).map(|i| 0x3800 + i).collect();
        let sv: Vec<u16> = (0..256).map(|i| 0x3500 + i).collect();
        let x: Vec<f64> = (0..128).map(|i| (i as f64 * 0.35).sin()).collect();
        let expected = project(Codebook::Mul1, &data, 8, &su, &sv, &x).unwrap();
        let scales = |v: &[u16]| v.iter().copied().map(fp16_to_f32).collect::<Vec<_>>();
        let rows = reconstruct_mul1(&data, 16, &scales(&su), &scales(&sv)).unwrap();
        for (row, y) in rows.chunks_exact(128).zip(expected) {
            let actual: f64 = row.iter().zip(&x).map(|(a, b)| f64::from(*a) * b).sum();
            assert!((actual - y).abs() < 1e-5);
        }
    }

    // Golden tiles and projection from exllamav3 db26d5d8, tests/testlib/trellis.py.
    #[test]
    fn tiles_match_upstream_binary16_in_fragment_order() {
        for (bits, expected) in [
            (1, 0x6cc6e023e042b6b7_u64),
            (2, 0xaa726284c841f9ca),
            (4, 0xdd6aee543e91a2b7),
            (8, 0x4113f028142da6b7),
        ] {
            let data: Vec<u8> = (0..32 * bits).map(|i| (197 * i + 7) as u8).collect();
            let tile = decode_mcg_tile(&data, bits).unwrap();
            let hash = fingerprint(&tile);
            assert_eq!(hash, expected, "{bits} bits");
        }
    }

    fn fingerprint(words: &[u16]) -> u64 {
        words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .fold(0xcbf29ce484222325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
            })
    }

    #[test]
    fn mul1_matches_upstream_binary16_table_and_integer_rate_tiles() {
        assert_eq!(fingerprint(Codebook::Mul1.table()), 0x55e1c748ed9f0cd7);
        let expected = [
            0xec8533442eaf96b,
            0xfeaa26faaf25b70c,
            0x375c09beac934356,
            0xc6924c0d3013c697,
            0x32eafa176749adc3,
            0xda36846d34f5cf45,
            0x34558c80018e7400,
            0xe8ac1ab767621de8,
        ];
        for (bits, hash) in (1..=8).zip(expected) {
            let data: Vec<u8> = (0..32 * bits).map(|i| (197 * i + 7) as u8).collect();
            let tile = decode_tile(Codebook::Mul1, &data, bits).unwrap();
            assert_eq!(fingerprint(&tile), hash, "{bits} bits");
        }
    }

    #[test]
    fn rectangular_projection_matches_upstream_with_both_scale_vectors() {
        let data: Vec<u8> = (0..8 * 16 * 64)
            .map(|i| (197 * i + 7 + 121 * (i / 16)) as u8)
            .collect();
        let input: Vec<f64> = (0..128).map(|i| f64::from(i % 29 - 14) / 32.0).collect();
        let su: Vec<u16> = (0..128)
            .map(|i| f32_to_f16_bits((i % 11 - 5) as f32 / 8.0))
            .collect();
        let sv: Vec<u16> = (0..256)
            .map(|i| f32_to_f16_bits((i % 13 - 6) as f32 / 8.0))
            .collect();
        let result = project_mcg(&data, 2, &su, &sv, &input).unwrap();
        for (i, expected) in [
            (0, 0.5195783749222762),
            (17, 0.05001263692975057),
            (63, -0.7655125483870509),
            (127, 1.078889228403568),
            (159, -0.42397470027208284),
            (255, -0.23291197419166548),
        ] {
            assert!((result[i] - expected).abs() < 1e-12, "output {i}");
        }
        let mul1 = project(Codebook::Mul1, &data, 2, &su, &sv, &input).unwrap();
        for (i, expected) in [
            (0, 0.2504735238617292),
            (17, -0.33195986400824046),
            (63, 0.5223686908720999),
            (127, -0.39155768160708215),
            (159, 0.6530244985478927),
            (255, 0.11294608877506111),
        ] {
            assert!((mul1[i] - expected).abs() < 1e-12, "MUL1 output {i}");
        }
    }

    #[test]
    fn malformed_trellis_or_scale_geometry_is_refused() {
        assert!(decode_mcg_tile(&[0; 31], 1).is_err());
        assert!(decode_mcg_tile(&[], usize::MAX).is_err());
        assert!(project_mcg(&[], 1, &[0; 16], &[0; 128], &[0.0; 16]).is_err());
        assert!(project_mcg(&[0; 32], 1, &[0; 128], &[0; 128], &[0.0; 128]).is_err());
    }
}
