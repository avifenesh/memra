//! Physical layout of an Inkling attention cache plane. The format is fixed at load.
use super::{CudaSlice, Dev};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum KvFormat {
    F32,
    Q4,
    Q5,
    Q8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum KvLayout {
    F32,
    Q4,
    Q8,
    K4V5,
    K5V4,
    K8V5,
}

impl KvLayout {
    pub(super) fn configured(variable: &str) -> Result<Self, String> {
        match std::env::var(variable) {
            Err(std::env::VarError::NotPresent) => Ok(Self::F32),
            Ok(value) if value == "f32" => Ok(Self::F32),
            Ok(value) if variable == "MEMRA_INKLING_FULL_KV" && value == "q4" => Ok(Self::Q4),
            Ok(value) if value == "q8" => Ok(Self::Q8),
            Ok(value) if value == "k4v5" => Ok(Self::K4V5),
            Ok(value) if value == "k5v4" => Ok(Self::K5V4),
            Ok(value) if value == "k8v5" => Ok(Self::K8V5),
            _ => Err(format!("unsupported Inkling KV format for {variable}")),
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q4 => "q4_group32_f16_scale",
            Self::Q8 => "q8_group32_f16_scale",
            Self::K4V5 => "k4_v5_group32_f16_scale",
            Self::K5V4 => "k5_v4_group32_f16_scale",
            Self::K8V5 => "k8_v5_group32_f16_scale",
        }
    }

    pub(super) fn planes(self) -> [KvFormat; 2] {
        use KvFormat::*;
        match self {
            Self::F32 => [F32, F32],
            Self::Q4 => [Q4, Q4],
            Self::Q8 => [Q8, Q8],
            Self::K4V5 => [Q4, Q5],
            Self::K5V4 => [Q5, Q4],
            Self::K8V5 => [Q8, Q5],
        }
    }

    pub(super) fn packed_bits(self) -> Option<(i32, i32)> {
        match self {
            Self::F32 => None,
            Self::Q4 => Some((4, 4)),
            Self::Q8 => Some((8, 8)),
            Self::K4V5 => Some((4, 5)),
            Self::K5V4 => Some((5, 4)),
            Self::K8V5 => Some((8, 5)),
        }
    }

    pub(super) fn sizes(self, width: usize, rows: usize) -> Result<[usize; 2], String> {
        let elements = width.checked_mul(rows).ok_or("KV plane size overflow")?;
        let [key, value] = self.planes();
        Ok([key.bytes(elements)?, value.bytes(elements)?])
    }
}

impl KvFormat {
    pub(super) fn bytes(self, elements: usize) -> Result<usize, String> {
        match self {
            Self::F32 => elements.checked_mul(4),
            Self::Q4 if elements.is_multiple_of(32) => (elements / 32).checked_mul(18),
            Self::Q5 if elements.is_multiple_of(32) => (elements / 32).checked_mul(22),
            Self::Q8 if elements.is_multiple_of(32) => (elements / 32).checked_mul(34),
            _ => return Err("packed KV needs groups of 32 components".into()),
        }
        .ok_or_else(|| "KV cache size overflow".into())
    }

    pub(super) fn observe(
        self,
        dev: &Dev,
        plane: &CudaSlice<u8>,
        elements: usize,
    ) -> Result<Vec<f32>, String> {
        let bytes = dev.down(plane, 0, self.bytes(elements)?)?;
        Ok(match self {
            Self::F32 => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            Self::Q8 => bytes
                .chunks_exact(34)
                .flat_map(|group| {
                    let scale =
                        memra_gguf::dequant::fp16_to_f32(u16::from_le_bytes([group[0], group[1]]));
                    group[2..]
                        .iter()
                        .map(move |&code| scale * (code as i8) as f32)
                })
                .collect(),
            Self::Q4 | Self::Q5 => {
                let mut values = Vec::with_capacity(elements);
                for group in bytes.chunks_exact(self.bytes(32)?) {
                    let scale =
                        memra_gguf::dequant::fp16_to_f32(u16::from_le_bytes([group[0], group[1]]));
                    for lane in 0..32 {
                        let low = (group[2 + lane / 2] >> (4 * (lane % 2))) & 15;
                        let code = if self == Self::Q5 {
                            let high = (group[18 + lane / 8] >> (lane % 8)) & 1;
                            i32::from(low | (high << 4)) - 15
                        } else {
                            i32::from(low) - 7
                        };
                        values.push(scale * code as f32);
                    }
                }
                values
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{KvFormat, KvLayout};

    #[test]
    fn asymmetric_plane_extents_include_the_high_bit_and_independent_scales() {
        assert_eq!(KvLayout::K4V5.sizes(1024, 1).unwrap(), [576, 704]);
        assert_eq!(KvLayout::K5V4.sizes(1024, 1).unwrap(), [704, 576]);
        let full = KvLayout::K4V5.sizes(1024, 262144).unwrap();
        assert_eq!((full[0] + full[1]) * 8, 5usize << 29);
        assert!(KvLayout::K4V5.sizes(33, 1).is_err());
        assert!(KvLayout::K8V5.sizes(1024, usize::MAX).is_err());
    }

    #[test]
    fn full_cache_sizes_include_every_group_scale() {
        let elements = 262144 * 8 * 128;
        assert_eq!(KvFormat::Q4.bytes(elements).unwrap() * 2 * 8, 9 << 28);
        assert_eq!(
            KvFormat::F32.bytes(elements).unwrap() * 2 * 8,
            16usize << 30
        );
        assert_eq!(KvFormat::Q8.bytes(elements).unwrap() * 2 * 8, 17usize << 28);
        assert!(KvFormat::Q4.bytes(33).is_err());
        assert!(KvFormat::Q8.bytes(33).is_err());
        assert!(KvFormat::F32.bytes(usize::MAX).is_err());
    }
}
