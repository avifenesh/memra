//! Sparse excess next-grant probability for the currently routed experts of one layer.
pub(super) struct TransitionHints {
    rows: Vec<[u32; 8]>,
    gain: u8,
}

impl TransitionHints {
    pub(super) fn new(rows: Vec<[u32; 8]>, gain: u8, experts: usize) -> Result<Self, String> {
        if gain == 0 || rows.len() != experts || experts > 65536 {
            return Err("invalid decode transition table geometry or gain".into());
        }
        for row in &rows {
            for (i, &edge) in row.iter().enumerate() {
                let id = edge & 0xffff;
                if id as usize >= experts
                    || edge >> 16 > 64
                    || row[..i].iter().any(|prev| prev & 0xffff == id)
                {
                    return Err("invalid expert ID or Q6 probability in decode transitions".into());
                }
            }
        }
        Ok(Self { rows, gain })
    }

    pub(super) fn adjust(&self, routed: &[u32], scores: &mut [u8], scratch: &mut Vec<u16>) {
        scratch.resize(scores.len(), 0);
        scratch.fill(0);
        for &id in routed {
            for &edge in &self.rows[id as usize] {
                // A grant contains at most eight sessions. With the eight native
                // ranks and distinct destinations per row, each sum is <= 4096.
                let sum = &mut scratch[(edge & 0xffff) as usize];
                *sum = sum.saturating_add((edge >> 16) as u16);
            }
        }
        for (score, hint) in scores.iter_mut().zip(scratch.iter()) {
            let bonus = u32::from(*hint) * u32::from(self.gain) / 8;
            *score = score.saturating_add(bonus.min(u32::from(u8::MAX)) as u8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TransitionHints;

    #[test]
    fn transition_scores_round_after_accumulation_and_clear_on_reuse() {
        let mut row = [0, 1, 2, 3, 4, 5, 6, 7];
        row[2] |= 3 << 16;
        let hints = TransitionHints::new(vec![row; 8], 2, 8).unwrap();
        let mut scratch = Vec::new();
        let mut scores = [0; 8];
        hints.adjust(&[0, 0], &mut scores, &mut scratch);
        assert_eq!(scores[2], 1);
        scores[2] = 255;
        hints.adjust(&[0, 1, 2], &mut scores, &mut scratch);
        assert_eq!(scores[2], 255);
        let mut empty = [0; 8];
        hints.adjust(&[], &mut empty, &mut scratch);
        assert_eq!(empty, [0; 8]);
    }

    #[test]
    fn transition_table_rejects_bad_geometry_edges_and_gain() {
        let row = [0, 1, 2, 3, 4, 5, 6, 7];
        assert!(TransitionHints::new(vec![row; 8], 0, 8).is_err());
        assert!(TransitionHints::new(vec![row; 7], 2, 8).is_err());
        for invalid in [3, 8, (65 << 16) | 7] {
            let mut bad = row;
            bad[7] = invalid;
            assert!(TransitionHints::new(vec![bad; 8], 2, 8).is_err());
        }
    }
}
