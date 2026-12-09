//! Causal prompt lookup for greedy verification. Index trigrams once and compare longer suffixes exactly.
use std::collections::HashMap;

const MIN_SUFFIX: usize = 3;
const MAX_SUFFIX: usize = 16;
const OCCURRENCES: usize = 8;
pub(super) const MAX_PROPOSALS: usize = 7;

pub(super) struct History {
    tokens: Vec<u32>,
    followers: HashMap<[u32; MIN_SUFFIX], Vec<usize>>,
}

impl History {
    pub(super) fn new(prompt: &[u32]) -> Self {
        let mut history = Self {
            tokens: Vec::with_capacity(prompt.len()),
            followers: HashMap::new(),
        };
        for &id in prompt {
            history.push(id);
        }
        history
    }

    pub(super) fn push(&mut self, id: u32) {
        let end = self.tokens.len();
        if let Some(key) = self.tokens.last_chunk::<MIN_SUFFIX>() {
            self.followers.entry(*key).or_default().push(end);
        }
        self.tokens.push(id);
    }

    pub(super) fn draft(&self, limit: usize) -> Vec<u32> {
        if limit == 0 {
            return Vec::new();
        }
        let Some(positions) = self
            .tokens
            .last_chunk::<MIN_SUFFIX>()
            .and_then(|key| self.followers.get(key))
        else {
            return Vec::new();
        };
        let end = self.tokens.len();
        let maximum = end.min(MAX_SUFFIX);
        let mut longest = MIN_SUFFIX;
        let mut alive = [0; OCCURRENCES];
        let mut count = 0;
        for &start in positions.iter().rev() {
            let mut matched = MIN_SUFFIX;
            while matched < maximum.min(start)
                && self.tokens[end - matched - 1] == self.tokens[start - matched - 1]
            {
                matched += 1;
            }
            if matched > longest {
                longest = matched;
                count = 0;
            }
            if matched == longest && count < OCCURRENCES {
                alive[count] = start;
                count += 1;
                if count == OCCURRENCES && longest == maximum {
                    break;
                }
            }
        }
        let width = limit.min(MAX_PROPOSALS).min(2 * (longest - MIN_SUFFIX + 1));
        let mut proposal = Vec::with_capacity(width);
        for offset in 0..width {
            let mut votes = [(0u32, 0usize); OCCURRENCES];
            let mut distinct = 0;
            let mut total = 0;
            for &start in &alive[..count] {
                if let Some(&id) = self.tokens.get(start + offset) {
                    total += 1;
                    if let Some(vote) = votes[..distinct].iter_mut().find(|v| v.0 == id) {
                        vote.1 += 1;
                    } else {
                        votes[distinct] = (id, 1);
                        distinct += 1;
                    }
                }
            }
            let Some(&(winner, _)) = votes[..distinct].iter().find(|v| v.1 * 3 >= total * 2) else {
                break;
            };
            proposal.push(winner);
            let mut kept = 0;
            for i in 0..count {
                if self.tokens.get(alive[i] + offset) == Some(&winner) {
                    alive[kept] = alive[i];
                    kept += 1;
                }
            }
            count = kept;
        }
        proposal
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_longest_suffix_then_recent_consensus() {
        let h = History::new(&[9, 1, 2, 3, 8, 4, 5, 6, 0, 1, 2, 3, 7, 6, 9, 1, 2, 3]);
        assert_eq!(h.draft(7), [8, 4, 5, 6]);
        assert_eq!(h.draft(1), [8]);
        assert!(
            History::new(&[1, 2, 3, 4, 0, 1, 2, 3, 5, 9, 1, 2, 3])
                .draft(7)
                .is_empty()
        );
        assert!(History::new(&[1, 2, 3]).draft(7).is_empty());
    }

    #[test]
    fn votes_use_only_the_latest_eight_matches_and_observed_followers() {
        let mut ids = Vec::new();
        for i in 0..12 {
            ids.extend([100 + i, 1, 2, 3, if i < 6 { 4 } else { 5 }, 99]);
        }
        ids.extend([200, 1, 2, 3]);
        assert_eq!(History::new(&ids).draft(7), [5, 99]);
        assert_eq!(History::new(&[6, 6, 6, 6]).draft(7), [6]);
    }
}
