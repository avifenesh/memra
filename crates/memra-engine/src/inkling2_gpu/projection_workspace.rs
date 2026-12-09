//! Attention intermediates live together. Router logits and ranked expert outputs each
//! use the prefix of the same allocation later on the route's compute stream.

#[derive(Clone, Copy)]
pub(super) struct ProjectionLayout {
    pub(super) query: usize,
    pub(super) relative: usize,
    pub(super) sink: usize,
    pub(super) gate: usize,
    pub(super) key: usize,
    pub(super) value: usize,
    pub(super) convolved_key: usize,
    pub(super) convolved_value: usize,
    pub(super) dynamic_key: usize,
    pub(super) dynamic_value: usize,
    pub(super) output: usize,
    /// FP32 offset of the aligned FP64 score and value-fold region.
    pub(super) scores: usize,
    pub(super) score_words: usize,
    pub(super) max_heads: usize,
    pub(super) max_query_width: usize,
    pub(super) score_credit_bytes: usize,
    pub(super) words: usize,
}

impl ProjectionLayout {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        rows: usize,
        query: usize,
        relative: usize,
        heads: usize,
        kv: usize,
        dynamic: usize,
        router_width: usize,
        ranked_words: usize,
    ) -> Result<Self, String> {
        let mut end = 0usize;
        let mut plane = |width: usize| -> Result<usize, String> {
            // Preserve the alignment each former CUDA allocation supplied, even for one row.
            let start = end
                .checked_next_multiple_of(256 / size_of::<f32>())
                .ok_or("attention projection offset overflow")?;
            end = rows
                .checked_mul(width)
                .and_then(|n| start.checked_add(n))
                .ok_or("attention projection workspace overflow")?;
            Ok(start)
        };
        let router_words = rows
            .checked_mul(router_width)
            .ok_or("router workspace overflow")?;
        let mut layout = Self {
            query: plane(query)?,
            relative: plane(relative)?,
            sink: plane(heads)?,
            gate: plane(query)?,
            key: plane(kv)?,
            value: plane(kv)?,
            convolved_key: plane(kv)?,
            convolved_value: plane(kv)?,
            dynamic_key: plane(dynamic)?,
            dynamic_value: plane(dynamic)?,
            output: plane(query)?,
            scores: plane(0)?,
            score_words: 0,
            max_heads: heads,
            max_query_width: query,
            score_credit_bytes: 0,
            words: end.max(router_words).max(ranked_words),
        };
        layout.score_credit_bytes = (layout.words - layout.scores)
            .checked_mul(size_of::<f32>())
            .ok_or("score workspace credit overflow")?;
        Ok(layout)
    }

    pub(super) fn with_scores(mut self, score_words: usize) -> Result<Self, String> {
        let end = score_words
            .checked_mul(size_of::<f64>() / size_of::<f32>())
            .and_then(|n| self.scores.checked_add(n))
            .ok_or("attention score offset overflow")?;
        self.words = self.words.max(end);
        self.words
            .checked_mul(size_of::<f32>())
            .ok_or("projection workspace byte size overflow")?;
        self.score_words = score_words;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_planes_remain_aligned_disjoint_and_in_bounds() {
        for rows in [1, 3, 32, 1536, 2048] {
            for dynamic in [0, 17] {
                let layout =
                    ProjectionLayout::new(rows, 71, 9, 3, 19, dynamic, 13, rows * 33).unwrap();
                let planes = [
                    (layout.query, 71),
                    (layout.relative, 9),
                    (layout.sink, 3),
                    (layout.gate, 71),
                    (layout.key, 19),
                    (layout.value, 19),
                    (layout.convolved_key, 19),
                    (layout.convolved_value, 19),
                    (layout.dynamic_key, dynamic),
                    (layout.dynamic_value, dynamic),
                    (layout.output, 71),
                ];
                let mut end = 0;
                for (start, width) in planes {
                    assert_eq!(start * size_of::<f32>() % 256, 0);
                    assert!(start >= end);
                    end = start + rows * width;
                }
                end = end.next_multiple_of(64);
                assert_eq!(layout.scores, end);
                assert_eq!(layout.words, end);
                assert_eq!(layout.with_scores(31).unwrap().words, end + 62);
                let shared =
                    ProjectionLayout::new(rows, 71, 9, 3, 19, dynamic, 13, end + 512).unwrap();
                assert_eq!(shared.score_credit_bytes, 2048);
                assert_eq!(shared.with_scores(256).unwrap().words, end + 512);
                assert_eq!(shared.with_scores(257).unwrap().words, end + 514);
                assert!(shared.with_scores(usize::MAX).is_err());
                assert_eq!(
                    ProjectionLayout::new(rows, 71, 9, 3, 19, dynamic, 13, end + 3)
                        .unwrap()
                        .words,
                    end + 3
                );
                assert_eq!(
                    ProjectionLayout::new(rows, 71, 9, 3, 19, dynamic, end + 1, 0)
                        .unwrap()
                        .words,
                    rows * (end + 1)
                );
            }
        }
        assert!(ProjectionLayout::new(usize::MAX, 2, 2, 1, 1, 1, 1, 1).is_err());
        assert!(ProjectionLayout::new(1, usize::MAX, 1, 1, 1, 1, 1, 1).is_err());
    }
}
