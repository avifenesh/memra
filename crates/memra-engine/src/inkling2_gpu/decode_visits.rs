//! Recent routed experts for continuous sessions. Scoring affects slot addresses only.
use super::decode_slots::Slots;
use super::decode_transitions::TransitionHints;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VisitScoring {
    #[default]
    FourGrants,
    Decayed,
    Transitions,
}

#[derive(Default)]
pub(super) struct VisitRetention {
    scoring: VisitScoring,
    decayed: Vec<u16>,
    hint_scratch: Vec<u16>,
    grants: VecDeque<Vec<(usize, u64, Vec<u32>)>>,
    consecutive: usize,
    touched: Vec<u64>,
}

impl VisitRetention {
    pub(super) fn set_scoring(&mut self, scoring: VisitScoring) {
        if self.scoring != scoring {
            *self = Self {
                scoring,
                ..Self::default()
            };
        }
    }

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
        self.retain_with_hints(slots, sessions, routed, top, sizes, None, fill)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn retain_with_hints(
        &mut self,
        slots: &mut Slots,
        sessions: &[(usize, u64)],
        routed: &[u32],
        top: usize,
        sizes: &[usize],
        hints: Option<&TransitionHints>,
        fill: impl FnMut(u32, usize) -> Result<(), String>,
    ) -> Result<(Vec<(u32, usize)>, usize), String> {
        if (self.scoring == VisitScoring::Transitions) != hints.is_some() {
            return Err("transition retention requires a configured expert hint table".into());
        }
        if top == 0
            || sessions.is_empty()
            || sessions.len() > 8
            || sessions.len().checked_mul(top) != Some(routed.len())
            || routed.iter().any(|&id| id as usize >= sizes.len())
        {
            return Err("invalid joint decode visit grant".into());
        }
        let continuous = self.grants.back().is_some_and(|previous| {
            let follows = |&(id, pos): &(usize, u64)| {
                previous
                    .iter()
                    .any(|(old, at, _)| *old == id && at.checked_add(1) == Some(pos))
            };
            match self.scoring {
                VisitScoring::FourGrants => sessions.iter().any(follows),
                // The accumulator pools votes across the current cohort. A reused or
                // retired session invalidates that cohort's history. Reordering is fine.
                VisitScoring::Decayed | VisitScoring::Transitions => {
                    sessions.len() == previous.len() && sessions.iter().all(follows)
                }
            }
        });
        if !continuous {
            self.grants.clear();
            self.consecutive = 0;
            self.touched.clear();
            self.decayed.clear();
        }
        self.consecutive += 1;
        match self.scoring {
            VisitScoring::Decayed | VisitScoring::Transitions => {
                self.grants.clear();
                self.decayed.resize(sizes.len(), 0);
                for score in &mut self.decayed {
                    *score = (u32::from(*score) * 7 / 8) as u16;
                }
            }
            VisitScoring::FourGrants if self.grants.len() == 4 => {
                self.grants.pop_front();
            }
            VisitScoring::FourGrants => {}
        }
        let mut grant = Vec::with_capacity(sessions.len());
        for (&(id, pos), row) in sessions.iter().zip(routed.chunks_exact(top)) {
            let mut unique = Vec::with_capacity(top);
            for &e in row {
                if !unique.contains(&e) {
                    unique.push(e);
                    if matches!(
                        self.scoring,
                        VisitScoring::Decayed | VisitScoring::Transitions
                    ) {
                        // Q8 fixed point. Eight distinct sessions can add at most 8192
                        // per expert after the 7/8 decay, keeping the result in u16.
                        self.decayed[e as usize] += 4 * 256;
                    }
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
        if matches!(
            self.scoring,
            VisitScoring::Decayed | VisitScoring::Transitions
        ) {
            let mut scores: Vec<_> = self.decayed.iter().map(|v| (v >> 8) as u8).collect();
            if let Some(table) = hints {
                table.adjust(routed, &mut scores, &mut self.hint_scratch);
            }
            return slots.retain_by_visits(routed, sizes, &scores, &mut self.touched, step, fill);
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
    fn decayed_votes_follow_the_cohort_and_count_duplicate_ranks_once() {
        let mut slots = Slots::new(2);
        let mut history = VisitRetention::default();
        history.set_scoring(VisitScoring::Decayed);
        let sizes = [1; 3];
        for step in 0..128 {
            let mut sessions: Vec<_> = (0..8).map(|id| (id, step)).collect();
            if step % 2 == 1 {
                sessions.reverse();
            }
            history
                .retain(&mut slots, &sessions, &[1; 16], 2, &sizes, |_, _| Ok(()))
                .unwrap();
        }
        assert!(history.ranked());
        assert_eq!(history.decayed[1] >> 8, 255);
        history
            .retain(
                &mut slots,
                &[(0, 128), (7, 128)],
                &[2, 2, 2, 2],
                2,
                &sizes,
                |_, _| Ok(()),
            )
            .unwrap();
        assert_eq!(history.decayed, [0, 0, 8 * 256]);
        history
            .retain(
                &mut slots,
                &[(0, 0), (7, 129)],
                &[1, 1, 1, 1],
                2,
                &sizes,
                |_, _| Ok(()),
            )
            .unwrap();
        assert_eq!(history.decayed, [0, 8 * 256, 0]);
        assert!(!history.ranked());
        history.set_scoring(VisitScoring::FourGrants);
        assert!(history.decayed.is_empty());
    }

    #[test]
    fn transition_scoring_tracks_the_whole_cohort_and_resets_on_reuse() {
        let mut slots = Slots::new(2);
        let mut history = VisitRetention::default();
        history.set_scoring(VisitScoring::Transitions);
        let hints = TransitionHints::new(vec![[0, 1, 2, 3, 4, 5, 6, 7]; 8], 2, 8).unwrap();
        let sizes = [1; 8];
        for step in 0..12 {
            history
                .retain_with_hints(
                    &mut slots,
                    &[(0, step), (1, step)],
                    &[1, 2],
                    1,
                    &sizes,
                    Some(&hints),
                    |_, _| Ok(()),
                )
                .unwrap();
        }
        assert!(history.ranked());
        history
            .retain_with_hints(
                &mut slots,
                &[(0, 12), (2, 12)],
                &[1, 2],
                1,
                &sizes,
                Some(&hints),
                |_, _| Ok(()),
            )
            .unwrap();
        assert!(!history.ranked());
        assert_eq!(history.decayed[1], 4 * 256);
        assert_eq!(history.decayed[2], 4 * 256);
    }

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
