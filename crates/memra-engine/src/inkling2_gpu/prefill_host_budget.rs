//! Balance CPU work against GPU uploads among whole experts already admitted to the CPU.
use std::cell::Cell;
use std::num::NonZeroU64;

/// The two curves give host kernel nanoseconds per expert for one through eight visits.
/// The running scale belongs to one request, including its completed prefill layers.
pub struct HostVisitProfile {
    bandwidth: NonZeroU64,
    nanoseconds: [[u32; 8]; 2],
    initial_milli: u32,
    adaptive: bool,
    recent: Cell<[[u32; 4]; 2]>,
}

#[derive(Clone, Copy)]
pub(super) struct Prediction {
    width: usize,
    unscaled_ns: u64,
}

impl HostVisitProfile {
    pub fn new(
        bandwidth: NonZeroU64,
        nanoseconds: [[u32; 8]; 2],
        initial_milli: u32,
        adaptive: bool,
    ) -> Result<Self, &'static str> {
        if initial_milli == 0
            || nanoseconds
                .iter()
                .any(|c| c[0] == 0 || c.windows(2).any(|w| w[0] > w[1]))
        {
            return Err(
                "expected a positive initial scale and positive nondecreasing host visit costs",
            );
        }
        Ok(Self {
            bandwidth,
            nanoseconds,
            initial_milli,
            adaptive,
            recent: Cell::new([[0; 4]; 2]),
        })
    }

    fn scale(&self, width: usize) -> u32 {
        let recent = self.recent.get();
        let mut samples = if recent[width][3] > 0 {
            recent[width]
        } else {
            recent[1 - width]
        };
        samples.sort_unstable();
        let values = &samples[samples.partition_point(|v| *v == 0)..];
        if values.is_empty() {
            return self.initial_milli;
        }
        let left = values[(values.len() - 1) / 2];
        let right = values[values.len() / 2];
        left + (right - left) / 2
    }

    pub(super) fn observe(&self, prediction: Prediction, measured_ns: u64) -> bool {
        if self.adaptive && measured_ns > 0 && prediction.unscaled_ns > 0 {
            let scale = ((measured_ns as u128 * 1000) / prediction.unscaled_ns as u128)
                .clamp(1, u32::MAX as u128) as u32;
            let mut recent = self.recent.get();
            recent[prediction.width].rotate_left(1);
            recent[prediction.width][3] = scale;
            self.recent.set(recent);
            return true;
        }
        false
    }

    fn choose(
        &self,
        width: usize,
        experts: &mut [Expert],
        cold: u128,
        result_bytes: usize,
        keep: &mut [bool],
    ) -> Option<Prediction> {
        experts.sort_unstable_by_key(|e| (e.uses, e.id));
        let multiplier = self.bandwidth.get() as u128 * self.scale(width) as u128;
        let mut wire = cold;
        let mut ns = 0u64;
        let mut best = (cold, 0usize, 0u64);
        for (i, e) in experts.iter().enumerate() {
            ns += u64::from(self.nanoseconds[width][e.uses - 1]);
            wire = wire - e.bytes as u128 + e.uses as u128 * result_bytes as u128;
            // Divide before multiplying the sum: each represented ns*scale*bandwidth
            // fits u128; an accumulated layer can exceed that product for extreme inputs.
            let denom = 1_000_000_000_000u128;
            let cpu = ns as u128 * (multiplier / denom) + ns as u128 * (multiplier % denom) / denom;
            let finish = cpu.max(wire);
            if finish < best.0 {
                best = (finish, i + 1, ns);
            }
        }
        for e in &experts[..best.1] {
            keep[e.id] = true;
        }
        (best.2 > 0).then_some(Prediction {
            width,
            unscaled_ns: best.2,
        })
    }
}

struct Expert {
    id: usize,
    uses: usize,
    bytes: usize,
}

struct TransferCost {
    cold_bytes: u128,
    output_bytes_per_pair: u128,
    cpu_bytes_per_pair: u128,
}

impl TransferCost {
    fn completion(&self, pairs: usize, saved_weights: u128) -> u128 {
        let pairs = pairs as u128;
        (pairs * self.cpu_bytes_per_pair)
            .max(self.cold_bytes - saved_weights + pairs * self.output_bytes_per_pair)
    }
}

fn select(experts: &mut [Expert], cost: &TransferCost, keep: &mut [bool]) {
    let Some(first) = experts.first() else { return };
    let all_pairs = experts.iter().map(|e| e.uses).sum::<usize>();
    let all_saved = experts.iter().map(|e| e.bytes as u128).sum::<u128>();
    let minimum_dma = cost.cold_bytes - all_saved + all_pairs as u128 * cost.output_bytes_per_pair;
    if all_pairs as u128 * cost.cpu_bytes_per_pair <= minimum_dma {
        for e in experts {
            keep[e.id] = true;
        }
        return;
    }
    if experts.iter().all(|e| e.bytes == first.bytes) {
        // At fixed expert count, the least-used experts minimize CPU and result transfers.
        experts.sort_unstable_by_key(|e| (e.uses, e.id));
        let (mut pairs, mut saved) = (0, 0);
        let (mut best_cost, mut count) = (cost.cold_bytes, 0);
        for (i, e) in experts.iter().enumerate() {
            pairs += e.uses;
            saved += e.bytes as u128;
            let finish = cost.completion(pairs, saved);
            if finish < best_cost {
                (best_cost, count) = (finish, i + 1);
            }
        }
        for e in &experts[..count] {
            keep[e.id] = true;
        }
        return;
    }

    // Mixed payloads: at each exact number of CPU pairs retain the greatest saved
    // weight size. Above this limit CPU time alone exceeds the all-GPU alternative.
    let limit = (all_pairs as u128).min(cost.cold_bytes / cost.cpu_bytes_per_pair) as usize;
    let words = (limit + 1).div_ceil(64);
    let mut choices = vec![0u64; words * experts.len()];
    let mut savings = vec![0u128; limit + 1];
    let mut reachable = 0;
    for (i, e) in experts.iter().enumerate() {
        reachable = limit.min(reachable + e.uses);
        for n in (e.uses..=reachable).rev() {
            let prior = n - e.uses;
            if prior > 0 && savings[prior] == 0 {
                continue;
            }
            let saved = savings[prior] + e.bytes as u128;
            if saved > savings[n] {
                savings[n] = saved;
                choices[i * words + n / 64] |= 1 << (n % 64);
            }
        }
    }
    let mut n = (0..=limit)
        .filter(|&n| n == 0 || savings[n] > 0)
        .min_by_key(|&n| cost.completion(n, savings[n]))
        .unwrap_or(0);
    for (i, e) in experts.iter().enumerate().rev() {
        if choices[i * words + n / 64] & (1 << (n % 64)) != 0 {
            keep[e.id] = true;
            n -= e.uses;
        }
    }
    debug_assert_eq!(n, 0);
}

/// Prices each distinct routed cold weight once; resident weights have zero upload bytes.
/// The byte-equivalent CPU cost is measured transfer bytes/s divided by host pairs/s.
pub(super) fn trim(
    ranks: &mut [Vec<usize>],
    ids: &[u32],
    top: usize,
    sizes: &[usize],
    result_bytes: usize,
    cpu_bytes_per_pair: NonZeroU64,
) -> Result<(), &'static str> {
    assign(
        ranks,
        ids,
        top,
        sizes,
        result_bytes,
        Some(cpu_bytes_per_pair),
        None,
        |_| None,
    )
    .map(|_| ())
}

/// Mixed layouts and visit counts beyond the calibration table use the caller's flat
/// fallback, or keep whole-expert admission when no fallback was provided.
#[allow(clippy::too_many_arguments)]
pub(super) fn assign(
    ranks: &mut [Vec<usize>],
    ids: &[u32],
    top: usize,
    sizes: &[usize],
    result_bytes: usize,
    flat: Option<NonZeroU64>,
    profile: Option<&HostVisitProfile>,
    bits: impl Fn(usize) -> Option<u8>,
) -> Result<Option<Prediction>, &'static str> {
    if top == 0 || ranks.len().checked_mul(top) != Some(ids.len()) {
        return Err("invalid host budget route shape");
    }
    let mut uses = vec![0usize; sizes.len()];
    let mut hosted = vec![0usize; sizes.len()];
    for (row, slots) in ids.chunks_exact(top).zip(ranks.iter()) {
        if slots.windows(2).any(|s| s[0] >= s[1]) {
            return Err("invalid budgeted rank ordering");
        }
        for &id in row {
            *uses
                .get_mut(id as usize)
                .ok_or("invalid budgeted expert id")? += 1;
        }
        for &slot in slots {
            let id = *row.get(slot).ok_or("invalid budgeted rank slot")? as usize;
            hosted[id] += 1;
        }
    }
    let mut cold_bytes = 0;
    let mut candidates = Vec::new();
    for (id, &bytes) in sizes.iter().enumerate() {
        if uses[id] == 0 {
            continue;
        }
        cold_bytes += bytes as u128;
        if hosted[id] == 0 {
            continue;
        }
        if hosted[id] != uses[id] || bytes == 0 {
            return Err("budget requires whole cold experts");
        }
        if bytes as u128 > uses[id] as u128 * result_bytes as u128 {
            candidates.push(Expert {
                id,
                uses: uses[id],
                bytes,
            });
        }
    }
    if candidates.is_empty() {
        for slots in ranks {
            slots.clear();
        }
        return Ok(None);
    }
    let mut keep = vec![false; sizes.len()];
    let shaped = profile.and_then(|p| {
        let first = candidates.first()?;
        let width = match bits(first.id)? {
            3 => 0,
            4 => 1,
            _ => return None,
        };
        candidates
            .iter()
            .all(|e| e.bytes == first.bytes && e.uses <= 8 && bits(e.id) == Some(3 + width as u8))
            .then_some((p, width))
    });
    let prediction = if let Some((profile, width)) = shaped {
        profile.choose(width, &mut candidates, cold_bytes, result_bytes, &mut keep)
    } else if let Some(rate) = flat {
        let cost = TransferCost {
            cold_bytes,
            output_bytes_per_pair: result_bytes as u128,
            cpu_bytes_per_pair: rate.get() as u128,
        };
        select(&mut candidates, &cost, &mut keep);
        None
    } else {
        return Ok(None);
    };
    for (row, slots) in ids.chunks_exact(top).zip(ranks) {
        slots.retain(|&slot| keep[row[slot] as usize]);
    }
    Ok(prediction)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visit_feedback_uses_only_completed_work_and_keeps_width_histories_separate() {
        let curve = [[30, 40, 50, 60, 70, 80, 90, 100]; 2];
        let profile =
            HostVisitProfile::new(NonZeroU64::new(1_000_000_000).unwrap(), curve, 1000, true)
                .unwrap();
        let ids = [0, 1, 2, 3];
        let original = vec![vec![0, 1], vec![0, 1]];
        let plan = |width| {
            let mut ranks = original.clone();
            let prediction = assign(
                &mut ranks,
                &ids,
                2,
                &[60; 4],
                1,
                None,
                Some(&profile),
                |_| Some(width),
            )
            .unwrap();
            (ranks.iter().map(Vec::len).sum::<usize>(), prediction)
        };
        let (initial, prediction) = plan(3);
        assert_eq!(initial, 3);
        profile.observe(prediction.unwrap(), 900);
        assert_eq!(plan(3).0, 0);
        assert_eq!(profile.scale(1), 10000);
        profile.observe(
            Prediction {
                width: 1,
                unscaled_ns: 100,
            },
            120,
        );
        assert_eq!((profile.scale(0), profile.scale(1)), (10000, 1200));
        assert_eq!(plan(4).0, 3);
        for multiple in [3, 4, 2, 7, 8] {
            profile.observe(
                Prediction {
                    width: 0,
                    unscaled_ns: 100,
                },
                100 * multiple,
            );
        }
        assert_eq!(profile.scale(0), 5500);
        assert_eq!(profile.scale(1), 1200);
        let mut mixed = original.clone();
        let pred = assign(
            &mut mixed,
            &ids,
            2,
            &[60; 4],
            1,
            None,
            Some(&profile),
            |id| Some(if id == 0 { 3 } else { 4 }),
        )
        .unwrap();
        assert!(pred.is_none());
        assert_eq!(mixed, original);
    }

    #[test]
    fn calibrated_choice_matches_exhaustive_whole_expert_subsets() {
        let mut state = 719u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state >> 32
        };
        for i in 0..160 {
            let n = 1 + next() as usize % 9;
            let mut candidates: Vec<_> = (0..n)
                .map(|id| Expert {
                    id,
                    uses: 1 + next() as usize % 15,
                    bytes: if i % 3 == 0 {
                        220
                    } else {
                        40 + next() as usize % 200
                    },
                })
                .collect();
            let result_bytes = next() as u128 % 6;
            let cost = TransferCost {
                cold_bytes: candidates.iter().map(|e| e.bytes as u128).sum::<u128>()
                    + (next() % 200) as u128,
                cpu_bytes_per_pair: 1 + (next() % 170) as u128,
                output_bytes_per_pair: result_bytes,
            };
            let score = |mask: usize| {
                let picked = candidates.iter().filter(|e| mask & (1 << e.id) != 0);
                let pairs = picked.clone().map(|e| e.uses).sum();
                let saved = picked.map(|e| e.bytes as u128).sum();
                (cost.completion(pairs, saved), pairs)
            };
            let expected = (0..1usize << n).map(score).min().unwrap();
            candidates.retain(|e| e.bytes as u128 > result_bytes * e.uses as u128);
            let mut keep = vec![false; n];
            select(&mut candidates, &cost, &mut keep);
            let chosen: Vec<_> = candidates.iter().filter(|e| keep[e.id]).collect();
            let pairs = chosen.iter().map(|e| e.uses).sum();
            let saved = chosen.iter().map(|e| e.bytes as u128).sum();
            assert_eq!((cost.completion(pairs, saved), pairs), expected);
        }
    }

    #[test]
    fn trimming_preserves_rows_and_slots_and_counts_gpu_only_weights_once() {
        let ids = [0, 1, 2, 2, 0, 1];
        let sizes = [0, 10, 33];
        let original = vec![vec![1], vec![2]];
        for (rate, selected) in [(1, true), (20, true), (22, false), (u64::MAX, false)] {
            let mut ranks = original.clone();
            trim(
                &mut ranks,
                &ids,
                3,
                &sizes,
                1,
                NonZeroU64::new(rate).unwrap(),
            )
            .unwrap();
            assert_eq!(
                ranks,
                if selected {
                    original.clone()
                } else {
                    vec![vec![], vec![]]
                }
            );
        }
        for malformed in [
            vec![vec![1], vec![]],
            vec![vec![1, 1], vec![]],
            vec![vec![4], vec![]],
        ] {
            let mut ranks = malformed;
            assert!(trim(&mut ranks, &ids, 3, &sizes, 1, NonZeroU64::MIN).is_err());
        }
    }
}
