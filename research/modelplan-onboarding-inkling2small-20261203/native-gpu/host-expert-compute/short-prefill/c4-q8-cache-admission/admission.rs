//! Score candidates before calling Memra's existing cache admission and eviction path.
#[derive(Clone, Copy)]
pub struct Policy {
    pub horizon: u32,
    pub current_quarters: u32,
    pub prior_grants: u32,
}

pub struct AdmissionHistory {
    frequency: [u32; 384],
    touched: Vec<u64>,
}

impl AdmissionHistory {
    pub fn new(capacity: usize) -> Self {
        Self {
            frequency: [0; 384],
            touched: vec![0; capacity],
        }
    }

    pub fn retain(
        &mut self,
        policy: Policy,
        step: u64,
        sizes: &[usize],
        prompt_counts: &[u16],
        slots: &mut crate::decode_slots::Slots,
        picks: &[u32],
        fill: impl FnMut(u32, usize) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut scores = [0u8; 384];
        let divisor = 256 * (policy.horizon / 8);
        for (expert, past) in self.frequency.iter_mut().enumerate() {
            *past = *past * (policy.horizon - 1) / policy.horizon;
            let prior = u32::from(prompt_counts[expert]) * policy.prior_grants * 1024 / 64;
            scores[expert] = ((*past + prior) / divisor).min(255) as u8;
        }
        // A user's duplicate route never votes twice. The full observation enters history.
        // Only its effect on admission during this same grant changes with the policy.
        for row in picks.chunks_exact(8) {
            for (rank, &id) in row.iter().enumerate() {
                if !row[..rank].contains(&id) {
                    self.frequency[id as usize] += 1024;
                }
            }
        }
        for (rank, &id) in picks.iter().enumerate() {
            if picks[..rank].contains(&id) {
                continue;
            }
            let count = picks
                .chunks_exact(8)
                .filter(|row| row.contains(&id))
                .count() as u32;
            let expert = id as usize;
            let prior = u32::from(prompt_counts[expert]) * policy.prior_grants * 1024 / 64;
            let credited = self.frequency[expert] - count * (4 - policy.current_quarters) * 256;
            scores[expert] = ((credited + prior) / divisor).min(255) as u8;
        }
        if step <= 11 {
            let (kept, _) = slots.retain_routed(picks, sizes, fill)?;
            for (_, slot) in kept {
                self.touched[slot] = step;
            }
        } else {
            slots.retain_by_visits(picks, sizes, &scores, &mut self.touched, step, fill)?;
        }
        Ok(())
    }
}
