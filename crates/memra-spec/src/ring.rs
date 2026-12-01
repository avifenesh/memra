//! Pure-CPU draft-KV sliding-window ring planning and tap-batch carry
//! scheduling.
//!
//! These algorithms are independent of device storage so the serving engine and
//! standalone CPU unit tests share the exact same ring compaction, growth,
//! rewind-refusal, and 256-row tap-batch partitioning rules.

/// One step of the production tap-batch carry schedule. Source offsets are
/// chunk-local; ingestion positions are absolute and batches span chunk and
/// boundary cuts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TapBatchOp {
    Copy {
        source: std::ops::Range<usize>,
        destination: usize,
    },
    Ingest(std::ops::Range<usize>),
}

/// 256-row tap-batch carry state machine, independent of device storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapBatchCarry {
    pub capacity: usize,
    pub pending: usize,
    pub next_position: usize,
}

impl TapBatchCarry {
    pub fn new(rows: usize, position: usize) -> Self {
        assert!(rows > 0);
        Self {
            capacity: rows.min(256),
            pending: 0,
            next_position: position,
        }
    }

    pub fn chunk<E>(
        &mut self,
        rows: usize,
        mut emit: impl FnMut(TapBatchOp) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut copied = 0;
        while copied < rows {
            let count = (self.capacity - self.pending).min(rows - copied);
            emit(TapBatchOp::Copy {
                source: copied..copied + count,
                destination: self.pending,
            })?;
            copied += count;
            self.pending += count;
            if self.pending == self.capacity {
                self.flush(&mut emit)?;
            }
        }
        Ok(())
    }

    pub fn flush<E>(&mut self, mut emit: impl FnMut(TapBatchOp) -> Result<(), E>) -> Result<(), E> {
        if self.pending > 0 {
            emit(TapBatchOp::Ingest(
                self.next_position..self.next_position + self.pending,
            ))?;
            self.next_position += self.pending;
            self.pending = 0;
        }
        Ok(())
    }
}

/// What `ensure_room` does before `add` rows land at logical `len`, given the
/// draft-KV ring geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingPlan {
    /// The rows fit: write at `len - base`.
    Fits,
    /// Move logical rows `[keep_from, len)` to physical row 0, then
    /// `base = keep_from`.
    Compact { keep_from: usize },
    /// Even the rows that must stay do not fit with `add`: reallocate
    /// `phys_rows` rows, carrying logical `[keep_from, len)` to the front.
    Grow { keep_from: usize, phys_rows: usize },
}

/// Pure ring arithmetic. `keep_from` never drops below `base` (those rows are
/// already gone), never below `len - window_rows` (the drafter still reads
/// them), and never below `pin` (a pending capture will export them).
pub fn ring_plan(
    len: usize,
    base: usize,
    phys_rows: usize,
    window_rows: usize,
    add: usize,
    pin: Option<usize>,
) -> RingPlan {
    debug_assert!(len >= base, "ring: len {len} below base {base}");
    let used = len - base;
    if used + add <= phys_rows {
        return RingPlan::Fits;
    }
    let mut keep_from = len.saturating_sub(window_rows);
    if let Some(pin) = pin {
        keep_from = keep_from.min(pin);
    }
    let keep_from = keep_from.max(base);
    let kept = len - keep_from;
    if kept + add <= phys_rows && keep_from > base {
        RingPlan::Compact { keep_from }
    } else {
        // Reallocate with a full window of slack past the rows that must stay,
        // saturating so a windowless drafter's `usize::MAX` window never wraps.
        RingPlan::Grow {
            keep_from,
            phys_rows: (kept + add).saturating_add(window_rows),
        }
    }
}

/// [`ring_plan`] with a soft keep folded in. Returns the plan and whether the
/// soft keep survives it. The soft keep lowers `keep_from` like a pin only when
/// that costs no allocation: if the plan with the keep differs from the plan
/// without it and is a `Grow`, the keep is dropped and the hard plan runs.
pub fn ring_keep_plan(
    len: usize,
    base: usize,
    phys_rows: usize,
    window_rows: usize,
    add: usize,
    pin: Option<usize>,
    keep: Option<usize>,
) -> (RingPlan, bool) {
    let hard = ring_plan(len, base, phys_rows, window_rows, add, pin);
    let Some(keep) = keep.filter(|&k| k >= base) else {
        return (hard, false);
    };
    let lowest = pin.map_or(keep, |p| p.min(keep));
    let soft = ring_plan(len, base, phys_rows, window_rows, add, Some(lowest));
    if soft != hard && matches!(soft, RingPlan::Grow { .. }) {
        (hard, false)
    } else {
        (soft, true)
    }
}

/// Why a drafter cannot rewind to `pos` and still equal a cold prime of the
/// first `pos` tokens, or `None` when it can. Rows `[pos - window_rows, pos)`
/// must still be resident (`base`) and must all exist (`floor`).
pub fn dkv_rewind_refusal(
    pos: usize,
    len: usize,
    base: usize,
    floor: usize,
    window_rows: usize,
) -> Option<&'static str> {
    let lo = pos.saturating_sub(window_rows);
    if pos > len {
        Some("the rewind point is past the drafter's length")
    } else if floor > lo {
        Some("the drafter has a context floor inside the rewind window")
    } else if base > lo {
        Some("the drafter ring compacted past the rewind window")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_plan_fits_compacts_and_grows_without_overflow() {
        const W: usize = 2064;
        const P: usize = 2 * W + 16;
        assert_eq!(ring_plan(0, 0, P, W, 16, None), RingPlan::Fits);
        assert_eq!(
            ring_plan(4130, 0, P, W, 16, None),
            RingPlan::Compact {
                keep_from: 4130 - W
            }
        );
        assert_eq!(
            ring_plan(4130, 0, P, W, 16, Some(0)),
            RingPlan::Grow {
                keep_from: 0,
                phys_rows: 4130 + 16 + W
            }
        );
        assert_eq!(
            ring_plan(0, 0, 5, usize::MAX, 16, None),
            RingPlan::Grow {
                keep_from: 0,
                phys_rows: usize::MAX
            }
        );
    }

    #[test]
    fn ring_keep_plan_drops_soft_keep_only_when_it_forces_grow() {
        const W: usize = 2064;
        const P: usize = 2 * W + 16;
        assert_eq!(
            ring_keep_plan(4130, 0, P, W, 16, None, Some(880)),
            (RingPlan::Compact { keep_from: 880 }, true)
        );
        assert_eq!(
            ring_keep_plan(4130, 0, P, W, 16, Some(20), Some(0)),
            (RingPlan::Compact { keep_from: 20 }, false)
        );
    }

    #[test]
    fn rewind_refusal_checks_length_floor_and_base() {
        const W: usize = 2064;
        assert_eq!(dkv_rewind_refusal(2944, 3200, 880, 0, W), None);
        assert!(dkv_rewind_refusal(2944, 2900, 0, 0, W).is_some());
        assert!(dkv_rewind_refusal(2944, 3200, 881, 0, W).is_some());
        assert!(dkv_rewind_refusal(2944, 3200, 0, 881, W).is_some());
    }

    #[test]
    fn tap_batch_carry_partitions_exact_256_row_batches() {
        let mut carry = TapBatchCarry::new(600, 10);
        let mut ingested = Vec::new();
        for chunk in [113usize, 200, 287] {
            carry
                .chunk(chunk, |op| -> Result<(), ()> {
                    if let TapBatchOp::Ingest(r) = op {
                        ingested.push(r);
                    }
                    Ok(())
                })
                .unwrap();
        }
        carry
            .flush(|op| -> Result<(), ()> {
                if let TapBatchOp::Ingest(r) = op {
                    ingested.push(r);
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(ingested, vec![10..266, 266..522, 522..610]);
        assert_eq!(carry.next_position, 610);
        assert_eq!(carry.pending, 0);
    }
}
