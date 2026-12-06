//! Quantized tensor types, CPU reference dequantization, NVFP4 repacking, and ModelOpt
//! mixed-precision quantization maps for the `memra` inference engine.
//!
//! Pure CPU crate with zero CUDA dependencies so quantization codecs, layout contracts, and
//! reference oracles compile and test independently of GPU toolchains or container parsers.

pub mod dequant;
pub mod exl3;
pub mod modelopt_quant;
pub mod nvfp4_repack;
#[doc(hidden)]
pub mod strict_json;

/// `ggml_type` ids: values are the on-disk integers (`ggml/include/ggml.h`).
/// Variant names mirror ggml's C enum exactly (`Q4_0`, `Q8_K`, ...) by design.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        use GgmlType::*;
        Some(match v {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2_K,
            11 => Q3_K,
            12 => Q4_K,
            13 => Q5_K,
            14 => Q6_K,
            15 => Q8_K,
            16 => IQ2_XXS,
            17 => IQ2_XS,
            18 => IQ3_XXS,
            19 => IQ1_S,
            20 => IQ4_NL,
            21 => IQ3_S,
            22 => IQ2_S,
            23 => IQ4_XS,
            24 => I8,
            25 => I16,
            26 => I32,
            27 => I64,
            28 => F64,
            29 => IQ1_M,
            30 => BF16,
            34 => TQ1_0,
            35 => TQ2_0,
            39 => MXFP4,
            40 => NVFP4,
            41 => Q1_0,
            _ => return None,
        })
    }

    /// `(block_size in elements, type_size in bytes)` from `ggml.c` `type_traits`.
    /// `bytes_for_n_elems = n_elems / block_size * type_size`.
    pub fn block_and_type_size(self) -> (u64, u64) {
        self.try_block_and_type_size()
            .unwrap_or_else(|| panic!("block_and_type_size not implemented for {self:?}"))
    }

    /// Exact encoded byte extent for a tensor geometry, or `None` on overflow, an unsupported
    /// storage layout, or a quantized element count that is not block-divisible. Manifest-backed
    /// sources use this same calculation as the GGUF parser so geometry and byte ranges cannot
    /// drift across formats before reaching native/CUDA consumers.
    pub fn checked_nbytes(self, ne: &[u64]) -> Option<u64> {
        let elements = ne
            .iter()
            .try_fold(1u64, |total, extent| total.checked_mul(*extent))?;
        let (block, type_size) = self.try_block_and_type_size()?;
        if !elements.is_multiple_of(block) {
            return None;
        }
        (elements / block).checked_mul(type_size)
    }

    /// Fallible form of [`Self::block_and_type_size`], returning `None` for storage formats
    /// without an implemented block layout (`TQ1_0`, `TQ2_0`, `Q1_0`).
    pub fn try_block_and_type_size(self) -> Option<(u64, u64)> {
        use GgmlType::*;
        Some(match self {
            F32 => (1, 4),
            F16 => (1, 2),
            BF16 => (1, 2),
            F64 => (1, 8),
            I8 => (1, 1),
            I16 => (1, 2),
            I32 => (1, 4),
            I64 => (1, 8),
            Q4_0 => (32, 18), // 2 (d) + 16 (16 bytes for 32x4bit)
            Q4_1 => (32, 20), // 2 d + 2 m + 16
            Q5_0 => (32, 22), // 2 d + 4 qh + 16
            Q5_1 => (32, 24), // 2 d + 2 m + 4 qh + 16
            Q8_0 => (32, 34), // 2 d + 32 int8
            Q8_1 => (32, 36), // 4 (d,s as fp16x2) + 32
            // k-quants, super-block QK_K=256
            Q2_K => (256, 84),
            Q3_K => (256, 110),
            Q4_K => (256, 144),
            Q5_K => (256, 176),
            Q6_K => (256, 210),
            Q8_K => (256, 292),
            IQ4_NL => (32, 18),
            IQ4_XS => (256, 136),
            // i-quants (all QK_K=256 super-blocks), sizes from ggml-common.h static_asserts
            IQ2_XXS => (256, 66),
            IQ2_XS => (256, 74),
            IQ2_S => (256, 82),
            IQ3_XXS => (256, 98),
            IQ3_S => (256, 110),
            IQ1_S => (256, 50),
            IQ1_M => (256, 56),
            MXFP4 => (32, 17), // 1 (E8M0 scale) + 16 (32x4bit e2m1)
            NVFP4 => (64, 36), // 4 (UE4M3 sub-scales, 1 per 16 elems) + 32 (64x4bit e2m1)
            TQ1_0 | TQ2_0 | Q1_0 => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::GgmlType;

    #[test]
    fn ggml_type_roundtrip_and_checked_nbytes() {
        for raw in 0..=45u32 {
            if let Some(ty) = GgmlType::from_u32(raw) {
                assert_eq!(ty as u32, raw);
            }
        }
        assert_eq!(GgmlType::NVFP4.block_and_type_size(), (64, 36));
        assert_eq!(GgmlType::MXFP4.block_and_type_size(), (32, 17));
        assert_eq!(GgmlType::NVFP4.checked_nbytes(&[64, 16]), Some(36 * 16));
        assert_eq!(GgmlType::NVFP4.checked_nbytes(&[32]), None);
        assert_eq!(GgmlType::Q1_0.checked_nbytes(&[256]), None);
        assert_eq!(GgmlType::F32.checked_nbytes(&[u64::MAX, 2]), None);
    }
}
