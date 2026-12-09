use std::ops::Range;

/// A bulk write must leave every older key needed by its first query intact.
/// Cold and short requests can borrow the ring rows their history has yet to fill.
pub(super) fn writable_rows(position: u64, window: usize, capacity: usize) -> usize {
    capacity - position.min((window - 1) as u64) as usize
}

/// Previously committed rows a speculative write could displace, in physical ring order.
pub(super) fn overwritten_ranges(
    position: u64,
    writes: usize,
    window: usize,
    capacity: usize,
) -> [Range<usize>; 2] {
    let free = writable_rows(position, window, capacity);
    let live = capacity - free;
    let displaced = writes.saturating_sub(free).min(live);
    let first = ((position - live as u64) % capacity as u64) as usize;
    let tail = displaced.min(capacity - first);
    [first..first + tail, 0..displaced - tail]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_writes_and_backup_preserve_queries_and_rejected_prefixes() {
        for window in [1, 3, 8, 11] {
            for tile in [1, 2, 7, 16] {
                for context in [2, 7, 15, 35] {
                    let cap = context.min(window - 1 + tile);
                    let window = window.min(cap);
                    for base in 0..context {
                        for end in base + 1..=context {
                            let mut ring = vec![usize::MAX; cap];
                            let history = base.saturating_sub(window - 1)..base;
                            for i in history.clone() {
                                ring[i % cap] = i;
                            }
                            let saved: Vec<_> =
                                overwritten_ranges(base as u64, end - base, window, cap)
                                    .into_iter()
                                    .flatten()
                                    .map(|i| (i, ring[i]))
                                    .collect();
                            let mut pos = base;
                            while pos < end {
                                let len = writable_rows(pos as u64, window, cap).min(end - pos);
                                assert!(len > 0);
                                for i in pos..pos + len {
                                    ring[i % cap] = i;
                                }
                                for i in pos.saturating_sub(window - 1)..pos + len {
                                    assert_eq!(ring[i % cap], i);
                                }
                                pos += len;
                            }
                            assert_eq!(
                                saved.len(),
                                history.clone().filter(|&i| ring[i % cap] != i).count()
                            );
                            for (i, token) in saved {
                                ring[i] = token;
                            }
                            assert!(history.clone().all(|i| ring[i % cap] == i));
                            // Replaying accepted inputs after rejection reconstructs every live key.
                            for i in base..end {
                                ring[i % cap] = i;
                                assert!(
                                    (i.saturating_sub(window - 1)..=i).all(|j| ring[j % cap] == j)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
