//! Replay incumbent, decayed, and rank-weighted retention through the same Memra slot implementation.
#[allow(dead_code)]
mod decode_slots;
#[allow(dead_code)]
mod decode_visits;
#[cfg(test)]
#[allow(dead_code)]
mod expert_waves;

use decode_slots::Slots;
use decode_visits::{VisitRetention, VisitScoring};
use std::collections::VecDeque;
use std::fs;
use std::io::{BufWriter, Write};

const AGES: [u16; 8] = [8, 6, 4, 3, 2, 2, 1, 1];
const RANKS: [u16; 8] = [4, 3, 3, 2, 2, 2, 1, 1];
const EXPERTS: usize = 384;

struct Grant {
    sessions: Vec<(usize, u64)>,
    picks: Vec<u32>,
}

#[derive(Default)]
struct Ranked {
    history: VecDeque<Grant>,
    touched: Vec<u64>,
    step: u64,
}

impl Ranked {
    fn advance(&mut self, sessions: &[(usize, u64)], picks: &[u32]) {
        assert!(!sessions.is_empty() && sessions.len() <= 8 && picks.len() == sessions.len() * 8);
        let continuous = self.history.back().is_some_and(|last| {
            sessions.iter().any(|&(id, pos)| {
                last.sessions
                    .iter()
                    .any(|&(other, old)| id == other && old.checked_add(1) == Some(pos))
            })
        });
        if !continuous {
            self.step = 0;
            self.history.clear();
            self.touched.fill(0);
        }
        self.step += 1;
        if self.history.len() == AGES.len() {
            self.history.pop_front();
        }
        self.history.push_back(Grant {
            sessions: sessions.to_vec(),
            picks: picks.to_vec(),
        });
    }

    fn scores(&self, sessions: &[(usize, u64)], use_rank: bool) -> [u8; EXPERTS] {
        let mut total = [0u16; EXPERTS];
        for (age, row) in self.history.iter().rev().enumerate() {
            for (&(id, pos), picks) in row.sessions.iter().zip(row.picks.chunks_exact(8)) {
                if !sessions
                    .iter()
                    .any(|&(active, now)| id == active && pos.checked_add(age as u64) == Some(now))
                {
                    continue;
                }
                for (rank, &expert) in picks.iter().enumerate() {
                    // A duplicate ID can occur only once in a session's contribution.
                    if !picks[..rank].contains(&expert) {
                        total[expert as usize] +=
                            AGES[age] * if use_rank { RANKS[rank] } else { 4 };
                    }
                }
            }
        }
        let divisor = (108 * sessions.len() as u16).div_ceil(255).max(1);
        total.map(|v| v.div_ceil(divisor) as u8)
    }

    fn retain(
        &mut self,
        slots: &mut Slots,
        sessions: &[(usize, u64)],
        picks: &[u32],
        sizes: &[usize],
        use_rank: bool,
        fill: impl FnMut(u32, usize) -> Result<(), String>,
    ) -> Result<(Vec<(u32, usize)>, usize), String> {
        self.advance(sessions, picks);
        self.touched.resize(slots.capacity(), 0);
        if self.step <= 11 {
            let result = slots.retain_routed(picks, sizes, fill)?;
            for &(_, slot) in &result.0 {
                self.touched[slot] = self.step;
            }
            return Ok(result);
        }
        slots.retain_by_visits(
            picks,
            sizes,
            &self.scores(sessions, use_rank),
            &mut self.touched,
            self.step,
            fill,
        )
    }
}

fn words(name: &str) -> Vec<u32> {
    let data = fs::read(name).unwrap();
    assert_eq!(data.len() % 4, 0);
    data.chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let routes = words(&args[1]);
    let sizes: Vec<_> = words(&args[2]).into_iter().map(|v| v as usize).collect();
    let caps = words(&args[3]);
    assert_eq!(sizes.len(), 48 * EXPERTS);
    assert_eq!(caps.len(), 48);
    assert_eq!(routes.len() % (63 * 48 * 32), 0);
    let mut out = BufWriter::new(fs::File::create(&args[4]).unwrap());
    for cohort in routes.chunks_exact(63 * 48 * 32) {
        let mut caches: Vec<_> = (0..4)
            .map(|arm| {
                caps.iter()
                    .map(|&cap| {
                        let mut visits = VisitRetention::default();
                        if arm == 1 {
                            visits.set_scoring(VisitScoring::Decayed);
                        }
                        (Slots::new(cap as usize), visits, Ranked::default())
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        for (step, grant) in cohort.chunks_exact(48 * 32).enumerate() {
            let sessions = [
                (0, step as u64),
                (1, step as u64 + 100),
                (2, step as u64 + 200),
                (3, step as u64 + 300),
            ];
            for (layer, picks) in grant.chunks_exact(32).enumerate() {
                let price = &sizes[layer * EXPERTS..(layer + 1) * EXPERTS];
                for (arm, cache) in caches.iter_mut().enumerate() {
                    let (slots, visits, ranked) = &mut cache[layer];
                    let mut transfers = 0u64;
                    for (i, &e) in picks.iter().enumerate() {
                        if !picks[..i].contains(&e) && !slots.contains(e) {
                            transfers += price[e as usize] as u64;
                        }
                    }
                    let mut fills = 0u64;
                    let fill = |id: u32, _| {
                        fills += price[id as usize] as u64;
                        Ok(())
                    };
                    if arm < 2 {
                        visits
                            .retain(slots, &sessions, picks, 8, price, fill)
                            .unwrap();
                    } else {
                        ranked
                            .retain(slots, &sessions, picks, price, arm == 3, fill)
                            .unwrap();
                    }
                    assert!(fills <= transfers);
                    for v in [transfers, fills] {
                        out.write_all(&v.to_le_bytes()).unwrap();
                    }
                }
            }
        }
    }
    out.flush().unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn honors_session_reordering_boundaries_and_duplicates() {
        let mut ranked = Ranked::default();
        ranked.advance(
            &[(2, 10), (7, 30)],
            &[1, 2, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        );
        ranked.advance(
            &[(7, 31), (2, 12)],
            &[
                20, 21, 22, 23, 24, 25, 26, 27, 30, 31, 32, 33, 34, 35, 36, 37,
            ],
        );
        let score = ranked.scores(&[(7, 31), (2, 12)], true);
        assert_eq!((score[1], score[2], score[9], score[20]), (0, 0, 24, 32));
        ranked.advance(&[(2, 0)], &[1, 2, 2, 4, 5, 6, 7, 8]);
        let score = ranked.scores(&[(2, 0)], true);
        assert_eq!(ranked.step, 1);
        assert_eq!((score[1], score[2], score[9]), (32, 24, 0));
    }
}
