//! Disjoint score ranges for a joint step on the existing ordered Q8 attention workspace.
const MAX_ROWS: usize = 8;
const HEADS: usize = 48;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct SessionView {
    pub keys: u64,
    pub values: u64,
    capacity: i64,
    position: i64,
    score_offset: i64,
    window: i32,
    live: i32,
}

pub(super) struct Plan {
    pub views: [SessionView; MAX_ROWS],
    pub count: usize,
}

impl Plan {
    pub fn new(
        spans: impl ExactSizeIterator<Item = (usize, usize, u64, usize, bool)>,
        window: Option<usize>,
        scratch_words: usize,
    ) -> Option<Self> {
        let count = spans.len();
        if !(2..=MAX_ROWS).contains(&count) {
            return None;
        }
        let mut views = [SessionView::default(); MAX_ROWS];
        let mut used = 0usize;
        for (row, (first, rows, pos, cap, q8)) in spans.enumerate() {
            if !q8 || first != row || rows != 1 || cap == 0 {
                return None;
            }
            let end = usize::try_from(pos).ok()?.checked_add(1)?;
            let window = window.map(|w| w.min(cap));
            let live = window.map_or(end, |w| end.min(w));
            if live == 0 || live > cap {
                return None;
            }
            views[row] = SessionView {
                capacity: i64::try_from(cap).ok()?,
                position: i64::try_from(pos).ok()?,
                score_offset: i64::try_from(used).ok()?,
                window: i32::try_from(window.unwrap_or(0)).ok()?,
                live: i32::try_from(live).ok()?,
                ..SessionView::default()
            };
            used = used.checked_add(live.checked_mul(HEADS)?)?;
            if used > scratch_words {
                return None;
            }
        }
        Some(Self { views, count })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_and_ring_capacities_select_exact_disjoint_subslices() {
        let rows = [(0, 1, 1044, 262144, true), (1, 1, 2000, 157, true)];
        let words = (1024 + 157) * HEADS;
        let plan = Plan::new(rows.into_iter(), Some(1024), words).unwrap();
        assert_eq!(
            (
                plan.count,
                plan.views[0].score_offset,
                plan.views[1].score_offset
            ),
            (2, 0, 1024 * 48)
        );
        assert_eq!(
            (
                plan.views[1].position,
                plan.views[1].live,
                plan.views[1].window
            ),
            (2000, 157, 157)
        );
        assert!(Plan::new(rows.into_iter(), Some(1024), words - 1).is_none());
        assert!(Plan::new(rows.into_iter(), None, words).is_none());
        assert_eq!(std::mem::size_of::<SessionView>(), 48);
    }

    #[test]
    fn accepts_real_c8_full_context_and_rejects_ineligible_requests() {
        let pos = [1044, 241, 244, 145, 165, 820, 170, 194];
        let rows: Vec<_> = pos
            .iter()
            .enumerate()
            .map(|(r, &p)| (r, 1, p, 262144, true))
            .collect();
        let words = pos.iter().sum::<u64>() as usize * HEADS + 8 * HEADS;
        assert!(Plan::new(rows.iter().copied(), None, words).is_some());
        assert!(Plan::new(rows.iter().copied(), None, words - 1).is_none());
        assert!(Plan::new(rows[..1].iter().copied(), None, words).is_none());
        let full = [(0, 1, 262143, 262144, true), (1, 1, 165, 177, true)];
        assert!(Plan::new(full.into_iter(), None, 262144 * HEADS).is_none());
        for late in [
            (1, 1, u64::MAX, 157, true),
            (2, 1, 150, 157, true),
            (1, 2, 150, 157, true),
            (1, 1, 150, 157, false),
        ] {
            assert!(Plan::new([rows[0], late].into_iter(), Some(1024), words).is_none());
        }
    }
}
