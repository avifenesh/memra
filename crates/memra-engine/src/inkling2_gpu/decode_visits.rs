//! Recent routed experts for continuous sessions. Scoring affects slot addresses only.
use super::decode_slots::Slots;
use std::collections::VecDeque;

#[derive(Default)]
pub(super) struct VisitRetention {
    grants: VecDeque<Vec<(usize, u64, Vec<u32>)>>,
    consecutive: usize,
    touched: Vec<u64>,
}

impl VisitRetention {
    pub(super) fn ranked(&self) -> bool {
        self.consecutive > 11
    }

    pub(super) fn retain(
        &mut self,
        slots: &mut Slots,
        sessions: &[(usize, u64)],
        routed: &[u32],
        top: usize,
        sizes: &[usize],
        fill: impl FnMut(u32, usize) -> Result<(), String>,
    ) -> Result<(Vec<(u32, usize)>, usize), String> {
        if top == 0
            || sessions.is_empty()
            || sessions.len() > 8
            || sessions.len().checked_mul(top) != Some(routed.len())
            || routed.iter().any(|&id| id as usize >= sizes.len())
        {
            return Err("invalid joint decode visit grant".into());
        }
        let continuous = self.grants.back().is_some_and(|previous| {
            sessions.iter().any(|&(id, pos)| {
                previous
                    .iter()
                    .any(|(old, at, _)| *old == id && at.checked_add(1) == Some(pos))
            })
        });
        if !continuous {
            self.grants.clear();
            self.consecutive = 0;
            self.touched.clear();
        }
        self.consecutive += 1;
        if self.grants.len() == 4 {
            self.grants.pop_front();
        }
        let mut grant = Vec::with_capacity(sessions.len());
        for (&(id, pos), row) in sessions.iter().zip(routed.chunks_exact(top)) {
            let mut unique = Vec::with_capacity(top);
            for &e in row {
                if !unique.contains(&e) {
                    unique.push(e);
                }
            }
            grant.push((id, pos, unique));
        }
        self.grants.push_back(grant);
        self.touched.resize(slots.capacity(), 0);
        let step = self.consecutive as u64;
        if self.consecutive <= 11 {
            let result = slots.retain_routed(routed, sizes, fill)?;
            for &(_, slot) in &result.0 {
                self.touched[slot] = step;
            }
            return Ok(result);
        }
        let mut scores = vec![0u8; sizes.len()];
        for (age, entries) in self.grants.iter().rev().enumerate() {
            for (id, pos, experts) in entries {
                if sessions
                    .iter()
                    .any(|&(active, now)| active == *id && pos.checked_add(age as u64) == Some(now))
                {
                    for &e in experts {
                        scores[e as usize] += 1;
                    }
                }
            }
        }
        slots.retain_by_visits(routed, sizes, &scores, &mut self.touched, step, fill)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_sessions_follow_ids_through_reordering_and_clear_on_rewind() {
        let mut slots = Slots::new(1);
        let mut policy = VisitRetention::default();
        let sizes = [1; 4];
        for t in 0..11 {
            let sessions = if t % 2 == 0 {
                [(7, t), (2, t + 50)]
            } else {
                [(2, t + 50), (7, t)]
            };
            policy
                .retain(&mut slots, &sessions, &[1, 1], 1, &sizes, |_, _| Ok(()))
                .unwrap();
        }
        let result = policy
            .retain(
                &mut slots,
                &[(7, 11), (2, 61)],
                &[2, 2],
                1,
                &sizes,
                |_, _| panic!("hot idle owner should survive"),
            )
            .unwrap();
        assert_eq!(result, (vec![], 0));
        let result = policy
            .retain(&mut slots, &[(7, 0)], &[2], 1, &sizes, |_, _| Ok(()))
            .unwrap();
        assert_eq!(result, (vec![(2, 0)], 1));
    }

    #[test]
    fn partial_fill_invalidates_only_its_victim_and_can_be_retried() {
        let mut slots = Slots::new(2);
        let mut touched = vec![0; 2];
        let sizes = [1; 4];
        slots.retain_routed(&[0, 1], &sizes, |_, _| Ok(())).unwrap();
        assert!(
            slots
                .retain_by_visits(
                    &[1, 2],
                    &sizes,
                    &[0, 3, 2, 0],
                    &mut touched,
                    12,
                    |_, _| Err("copy failed".into())
                )
                .is_err()
        );
        assert!(slots.contains(1) && !slots.contains(0) && !slots.contains(2));
        let result = slots
            .retain_by_visits(&[2, 1], &sizes, &[0, 3, 2, 0], &mut touched, 12, |_, _| {
                Ok(())
            })
            .unwrap();
        assert_eq!(result.1, 1);
        assert!(slots.contains(1) && slots.contains(2));
    }
}
