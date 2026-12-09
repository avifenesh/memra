use super::{Dev, ffi};
use core::ffi::c_void;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub(super) enum SmallBf16Method {
    GroupedTiles,
    GroupedSharedRows,
    SingleRowLoop,
    SharedWeights,
    SharedWeightsPadded,
    SharedWeightsSwizzled,
    SharedWeightsLoad16,
    SharedWeightsSwizzledLoad16,
}

#[derive(Default)]
pub struct SmallBf16Plan(BTreeMap<(usize, usize, usize), SmallBf16Method>);

impl SmallBf16Plan {
    /// Each rule names (joint rows, input width, output width, measured kernel).
    pub fn new(rules: Vec<(usize, usize, usize, String)>) -> Result<Self, String> {
        let mut plan = Self::default();
        for (rows, inputs, outputs, name) in rules {
            if !(2..=8).contains(&rows)
                || !(16..=6144).contains(&inputs)
                || !inputs.is_multiple_of(16)
                || !(1..=i32::MAX as usize).contains(&outputs)
            {
                return Err("unsupported small BF16 projection dimensions".into());
            }
            let method = match name.as_str() {
                "grouped_tiles" => SmallBf16Method::GroupedTiles,
                "grouped_shared_rows" => SmallBf16Method::GroupedSharedRows,
                "single_row_loop" => SmallBf16Method::SingleRowLoop,
                "shared_weights" => SmallBf16Method::SharedWeights,
                "shared_weights_padded" => SmallBf16Method::SharedWeightsPadded,
                "shared_weights_swizzled" => SmallBf16Method::SharedWeightsSwizzled,
                "shared_weights_load16" => SmallBf16Method::SharedWeightsLoad16,
                "shared_weights_swizzled_load16" => SmallBf16Method::SharedWeightsSwizzledLoad16,
                _ => return Err(format!("unknown small BF16 projection method {name}")),
            };
            if plan.0.insert((rows, inputs, outputs), method).is_some() {
                return Err("duplicate small BF16 projection dimensions".into());
            }
        }
        Ok(plan)
    }

    pub(super) fn method(
        &self,
        rows: usize,
        inputs: usize,
        outputs: usize,
    ) -> Option<SmallBf16Method> {
        self.0.get(&(rows, inputs, outputs)).copied()
    }
}

impl SmallBf16Method {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        self,
        dev: &Dev,
        x: u64,
        weights: u64,
        blocks: u64,
        y: u64,
        rows: usize,
        inputs: usize,
        outputs: usize,
    ) -> Result<(), String> {
        let w = weights as *const c_void;
        let table = blocks as *const c_void;
        let input = x as *const f32;
        let output = y as *mut f32;
        let width = inputs as i32;
        let cols = outputs as i32;
        match self {
            // Outside the independent attention projections there is a single output plane.
            Self::GroupedTiles => {
                return dev.launched("memra_ink2g_bf16_block_matrix", unsafe {
                    ffi::memra_ink2g_bf16_block_matrix(
                        input,
                        w,
                        table,
                        output,
                        rows as i32,
                        cols,
                        width,
                        dev.sp(),
                    )
                });
            }
            Self::SingleRowLoop => {
                for row in 0..rows {
                    dev.launched("memra_ink2g_bf16_block_matrix", unsafe {
                        ffi::memra_ink2g_bf16_block_matrix(
                            input.wrapping_add(row * inputs),
                            w,
                            table,
                            output.wrapping_add(row * outputs),
                            1,
                            cols,
                            width,
                            dev.sp(),
                        )
                    })?;
                }
            }
            Self::GroupedSharedRows
            | Self::SharedWeights
            | Self::SharedWeightsPadded
            | Self::SharedWeightsSwizzled
            | Self::SharedWeightsLoad16
            | Self::SharedWeightsSwizzledLoad16 => {
                dev.launched("memra_ink2g_bf16_shared_rows", unsafe {
                    ffi::memra_ink2g_bf16_shared_rows_layout(
                        input,
                        w,
                        table,
                        output,
                        rows as i32,
                        cols,
                        width,
                        match self {
                            Self::SharedWeightsPadded => 1,
                            Self::SharedWeightsSwizzled => 2,
                            Self::SharedWeightsLoad16 => 3,
                            Self::SharedWeightsSwizzledLoad16 => 4,
                            _ => 0,
                        },
                        dev.sp(),
                    )
                })?;
            }
        }
        dev.small_bf16_projections
            .set(dev.small_bf16_projections.get() + 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lookup_requires_the_measured_batch_and_matrix() {
        let make = |rows| (rows, 4608, 48, String::from("shared_weights"));
        let plan = SmallBf16Plan::new(vec![make(8), make(2)]).unwrap();
        assert!(matches!(
            plan.method(8, 4608, 48),
            Some(SmallBf16Method::SharedWeights)
        ));
        let padded =
            SmallBf16Plan::new(vec![(8, 4608, 48, "shared_weights_padded".into())]).unwrap();
        assert!(matches!(
            padded.method(8, 4608, 48),
            Some(SmallBf16Method::SharedWeightsPadded)
        ));
        assert!(padded.method(4, 4608, 48).is_none());
        assert!(plan.method(4, 4608, 48).is_none());
        assert!(plan.method(8, 48, 4608).is_none());
        assert!(SmallBf16Plan::new(vec![make(8), make(8)]).is_err());
        let grouped =
            SmallBf16Plan::new(vec![(8, 4608, 48, "grouped_shared_rows".into())]).unwrap();
        assert!(matches!(
            grouped.method(8, 4608, 48),
            Some(SmallBf16Method::GroupedSharedRows)
        ));
        assert!(grouped.method(4, 4608, 48).is_none());
        assert!(SmallBf16Plan::new(vec![make(1)]).is_err());
        assert!(SmallBf16Plan::new(vec![(2, 4608, 48, "other".into())]).is_err());
    }
}
