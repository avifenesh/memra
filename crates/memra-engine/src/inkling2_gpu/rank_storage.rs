//! Assign reusable output addresses to original token/rank pairs. Reclaim only after an
//! ordered reduction on the route stream. The host planner never touches expert values.
use super::expert_waves::ExpertWave;

/// A pending row whose result cannot yet be reduced has at most top-1 live outputs.
/// Reserve room for the next complete subtile before the earliest possible stream reduction.
/// Dense dispatches with local pair indices never need more than one subtile.
pub(super) fn reserved_slots(rows: usize, top: usize, tile: usize, dense: usize) -> usize {
    // Each compact record consumes two u32 per pair plus a destination id per row. The
    // split-mix plane that carries these records has 128 f64 values (256 words) per row.
    if dense > 65535 || !(1..=127).contains(&top) {
        return dense;
    }
    (rows * (top - 1) + tile).min(dense)
}

pub(super) struct Flush {
    pub after_pairs: usize,
    pub record_offset: usize,
    pub rows: usize,
}

pub(super) struct RankStorage {
    /// Subtile down addresses followed by reduction records `[row, slot0, ..., slotK]`.
    pub words: Vec<u32>,
    pub flushes: Vec<Flush>,
    pub slots: usize,
}

impl RankStorage {
    pub fn plan(
        waves: &[ExpertWave],
        rows: usize,
        top: usize,
        tile: usize,
        target: usize,
    ) -> Result<Self, &'static str> {
        let pairs = rows
            .checked_mul(top)
            .filter(|&n| n > 0 && n <= 65535)
            .ok_or("invalid compact expert dimensions")?;
        if tile == 0 || target == 0 {
            return Err("invalid compact expert tile or target");
        }
        let mut words = Vec::with_capacity(2 * pairs + rows);
        words.resize(pairs, 0);
        let mut address = vec![u32::MAX; pairs];
        let mut remaining = vec![top; rows];
        let mut free = Vec::new();
        let mut ready = Vec::new();
        let mut slots = 0;
        let mut written = 0;
        let mut flushes = Vec::new();
        let mut flush = |written,
                         ready: &mut Vec<usize>,
                         free: &mut Vec<u32>,
                         address: &[u32],
                         words: &mut Vec<u32>| {
            if ready.is_empty() {
                return;
            }
            flushes.push(Flush {
                after_pairs: written,
                record_offset: words.len(),
                rows: ready.len(),
            });
            for row in ready.drain(..) {
                let ordered = &address[row * top..(row + 1) * top];
                words.push(row as u32);
                words.extend_from_slice(ordered);
                free.extend_from_slice(ordered);
            }
        };
        for wave in waves {
            for chunk in wave.pairs.chunks(tile) {
                if slots - free.len() + chunk.len() > target {
                    flush(written, &mut ready, &mut free, &address, &mut words);
                }
                for &pair in chunk {
                    let pair = pair as usize;
                    let p = address
                        .get_mut(pair)
                        .ok_or("compact expert pair out of range")?;
                    if *p != u32::MAX {
                        return Err("duplicate compact expert pair");
                    }
                    let slot = free.pop().unwrap_or_else(|| {
                        slots += 1;
                        (slots - 1) as u32
                    });
                    *p = slot;
                    words[written] = slot;
                    written += 1;
                    let row = pair / top;
                    remaining[row] -= 1;
                    if remaining[row] == 0 {
                        ready.push(row);
                    }
                }
            }
        }
        if written != pairs {
            return Err("missing compact expert pairs");
        }
        flush(written, &mut ready, &mut free, &address, &mut words);
        debug_assert_eq!(free.len(), slots);
        debug_assert_eq!(words.len(), 2 * pairs + rows);
        Ok(Self {
            words,
            flushes,
            slots,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_records_reuse_only_after_original_rank_order_is_read() {
        let waves = [vec![5, 3, 0, 4, 2, 1, 8], vec![6, 7, 10, 9, 11]].map(|pairs| ExpertWave {
            pairs,
            uploads: vec![],
        });
        let p = RankStorage::plan(&waves, 4, 3, 2, 6).unwrap();
        assert!(p.slots < 12 && p.flushes.len() > 1);
        let mut values = vec![None; p.slots];
        let mut emitted = Vec::new();
        let mut written = 0;
        for wave in &waves {
            for chunk in wave.pairs.chunks(2) {
                for &pair in chunk {
                    let addr = p.words[written] as usize;
                    assert!(values[addr].replace(pair).is_none());
                    written += 1;
                }
                for f in p.flushes.iter().filter(|f| f.after_pairs == written) {
                    for record in
                        p.words[f.record_offset..f.record_offset + 4 * f.rows].chunks_exact(4)
                    {
                        let row = record[0];
                        for (rank, &addr) in record[1..].iter().enumerate() {
                            assert_eq!(values[addr as usize].take(), Some(3 * row + rank as u32));
                        }
                        emitted.push(row);
                    }
                }
            }
        }
        emitted.sort_unstable();
        assert_eq!(emitted, [0, 1, 2, 3]);
    }

    #[test]
    fn reserved_slots_cover_hostile_rank_order_and_the_largest_subtile() {
        for rows in [1, 7, 65, 129] {
            for top in [1, 3, 8, 16] {
                let dense = rows * top;
                let pairs = (0..top)
                    .flat_map(|k| (0..rows).map(move |r| (r * top + k) as u32))
                    .collect();
                let waves = [ExpertWave {
                    pairs,
                    uploads: Vec::new(),
                }];
                for tile in [1, 8, 64, dense] {
                    let bound = reserved_slots(rows, top, tile, dense);
                    let plan = RankStorage::plan(&waves, rows, top, tile, bound).unwrap();
                    assert!(plan.slots <= bound);
                    assert!(bound >= tile.min(dense));
                }
            }
        }
        assert_eq!(reserved_slots(3023, 8, 128, 3023 * 8), 21289);
        assert_eq!(reserved_slots(8192, 8, 128, 65536), 65536);
        assert_eq!(reserved_slots(9, 128, 8, 9 * 128), 9 * 128);
    }

    #[test]
    fn compact_records_reject_incomplete_or_invalid_routes() {
        for pairs in [vec![0], vec![0, 0], vec![0, 2]] {
            let wave = ExpertWave {
                pairs,
                uploads: vec![],
            };
            assert!(RankStorage::plan(&[wave], 1, 2, 1, 1).is_err());
        }
    }
}
