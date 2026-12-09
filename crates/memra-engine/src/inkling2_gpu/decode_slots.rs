//! Byte-bounded decode slots local to one expert layer. An entire routed row is protected until
//! the kernels using its descriptors are queued on the model stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    Hit(usize),
    Fill(usize),
    Bypass,
}

#[derive(Default)]
struct Slot {
    expert: Option<u32>,
    stamp: u64,
}

pub struct Slots {
    owners: Vec<Slot>,
    clock: u64,
}

pub(super) struct PromptRetention {
    pub(super) tail_rows: Vec<bool>,
    pub(super) per_layer: usize,
}

pub(super) fn validate_seeds(
    ids: &[u32],
    fixed: &[u32],
    capacity: usize,
    experts: usize,
) -> Result<(), String> {
    if ids.len() > capacity {
        return Err("decode seeds exceed base slot capacity".into());
    }
    let mut seen = vec![false; experts];
    for &id in fixed.iter().chain(ids) {
        let entry = seen
            .get_mut(id as usize)
            .ok_or("decode seed expert out of range")?;
        if std::mem::replace(entry, true) {
            return Err("duplicate or permanently resident decode seed".into());
        }
    }
    Ok(())
}

impl Slots {
    /// (slots holding an expert, all slots).
    pub(super) fn occupancy(&self) -> (usize, usize) {
        (
            self.owners.iter().filter(|s| s.expert.is_some()).count(),
            self.owners.len(),
        )
    }
    /// Publish only after every seed has reached its designated base slot. Empty slots
    /// keep stamp zero, so growing the borrowed tier uses free slots before any seed.
    pub(super) fn preload(
        &mut self,
        seeds: &[u32],
        mut upload: impl FnMut(u32, usize) -> Result<(), String>,
    ) -> Result<(), String> {
        if seeds.len() > self.owners.len() || self.owners.iter().any(|s| s.expert.is_some()) {
            return Err("decode preload requires enough empty base slots".into());
        }
        for (slot, &id) in seeds.iter().enumerate() {
            upload(id, slot)?;
        }
        for (slot, &id) in seeds.iter().enumerate() {
            self.clock += 1;
            self.publish(slot, id);
        }
        Ok(())
    }
    /// Rank only GPU-routed host weights in this grant. Existing active slots stay
    /// protected even when a request limits the number of newly considered experts.
    pub(super) fn prompt_order(
        &self,
        ids: &[u32],
        positions: Option<&[u32]>,
        top: usize,
        sizes: &[usize],
        policy: &PromptRetention,
    ) -> Result<Vec<u32>, String> {
        if top == 0 || positions.is_some_and(|p| p.len() != ids.len()) {
            return Err("invalid prompt retention ranks".into());
        }
        let mut scores = vec![(0usize, 0usize); sizes.len()];
        for (i, &id) in ids.iter().enumerate() {
            let rank = positions.map_or(i, |p| p[i] as usize);
            let recent = *policy
                .tail_rows
                .get(rank / top)
                .ok_or("prompt retention row out of range")?;
            let idx = id as usize;
            if *sizes
                .get(idx)
                .ok_or("prompt retention expert out of range")?
                != 0
            {
                scores[idx].0 += usize::from(recent);
                scores[idx].1 += 1;
            }
        }
        let mut ranked: Vec<u32> = scores
            .iter()
            .enumerate()
            .filter_map(|(id, score)| (score.1 > 0).then_some(id as u32))
            .collect();
        ranked.sort_unstable_by_key(|&id| (std::cmp::Reverse(scores[id as usize]), id));
        Ok(ranked
            .into_iter()
            .enumerate()
            .filter(|(i, id)| *i < policy.per_layer || self.contains(*id))
            .map(|(_, id)| id)
            .collect())
    }

    pub(super) fn capacity(&self) -> usize {
        self.owners.len()
    }

    /// Protect every active hit. A new admission may replace an idle owner only if its
    /// score is at least as high. Publication follows a successful complete upload.
    pub(super) fn retain_by_visits(
        &mut self,
        routed: &[u32],
        sizes: &[usize],
        scores: &[u8],
        touched: &mut [u64],
        step: u64,
        mut fill: impl FnMut(u32, usize) -> Result<(), String>,
    ) -> Result<(Vec<(u32, usize)>, usize), String> {
        if scores.len() != sizes.len() || touched.len() != self.owners.len() {
            return Err("invalid decode visit score geometry".into());
        }
        let mut active = vec![false; sizes.len()];
        let mut candidates = Vec::with_capacity(routed.len());
        for &id in routed {
            let e = id as usize;
            if *sizes.get(e).ok_or("routed expert out of range")? != 0
                && !std::mem::replace(&mut active[e], true)
            {
                candidates.push(id);
            }
        }
        self.clock += 1;
        let mut kept = Vec::with_capacity(self.owners.len());
        let mut victims = Vec::with_capacity(self.owners.len());
        for (slot, owner) in self.owners.iter_mut().enumerate() {
            if let Some(id) = owner.expert.filter(|&id| active[id as usize]) {
                owner.stamp = self.clock;
                touched[slot] = step;
                kept.push((id, slot));
            } else {
                victims.push(slot);
            }
        }
        candidates.retain(|&id| !self.contains(id));
        candidates.sort_by_key(|&id| std::cmp::Reverse(scores[id as usize]));
        let priority = |owner: Option<u32>| {
            owner
                .filter(|&id| sizes[id as usize] != 0)
                .map(|id| scores[id as usize])
        };
        victims.sort_unstable_by_key(|&slot| {
            (priority(self.owners[slot].expert), touched[slot], slot)
        });
        let mut fills = 0;
        for (id, slot) in candidates.into_iter().zip(victims) {
            if priority(self.owners[slot].expert).is_some_and(|old| old > scores[id as usize]) {
                break;
            }
            self.owners[slot] = Slot::default();
            touched[slot] = 0;
            fill(id, slot)?;
            self.publish(slot, id);
            touched[slot] = step;
            kept.push((id, slot));
            fills += 1;
        }
        Ok((kept, fills))
    }

    pub fn contains(&self, id: u32) -> bool {
        self.owners.iter().any(|slot| slot.expert == Some(id))
    }

    pub fn new(count: usize) -> Self {
        Self {
            owners: (0..count).map(|_| Slot::default()).collect(),
            clock: 0,
        }
    }
    pub fn lookup(&mut self, id: u32, active: &[u32]) -> Lookup {
        self.clock += 1;
        if let Some((slot, entry)) = self
            .owners
            .iter_mut()
            .enumerate()
            .find(|(_, x)| x.expert == Some(id))
        {
            entry.stamp = self.clock;
            return Lookup::Hit(slot);
        }
        let replace = self
            .owners
            .iter()
            .enumerate()
            .filter(|(_, x)| x.expert.is_none_or(|e| !active.contains(&e)))
            .min_by_key(|(_, x)| x.stamp)
            .map(|(slot, _)| slot);
        if let Some(slot) = replace {
            // A failed upload cannot leave an addressable previous expert or publish a partial new expert.
            self.owners[slot].expert = None;
            self.owners[slot].stamp = 0;
            Lookup::Fill(slot)
        } else {
            Lookup::Bypass
        }
    }
    pub fn publish(&mut self, slot: usize, id: u32) {
        self.owners[slot] = Slot {
            expert: Some(id),
            stamp: self.clock,
        };
    }
    pub fn clear(&mut self) {
        for slot in &mut self.owners {
            *slot = Slot::default();
        }
        self.clock = 0;
    }
    pub fn resize(&mut self, count: usize) {
        self.owners.resize_with(count, Slot::default);
    }

    /// Resolve each host expert once for all simultaneous decode rows. Keep late hits
    /// addressable until every rank using this layer has been submitted on its stream.
    pub fn retain_routed(
        &mut self,
        routed: &[u32],
        host_sizes: &[usize],
        mut fill: impl FnMut(u32, usize) -> Result<(), String>,
    ) -> Result<(Vec<(u32, usize)>, usize), String> {
        let mut seen = vec![false; host_sizes.len()];
        let mut active = Vec::new();
        for &id in routed {
            let i = id as usize;
            if *host_sizes.get(i).ok_or("routed expert out of range")? != 0 && !seen[i] {
                seen[i] = true;
                active.push(id);
            }
        }
        let mut addresses = Vec::with_capacity(active.len().min(self.owners.len()));
        let mut fills = 0;
        for &id in &active {
            let slot = match self.lookup(id, &active) {
                Lookup::Hit(slot) => slot,
                Lookup::Fill(slot) => {
                    fill(id, slot)?;
                    self.publish(slot, id);
                    fills += 1;
                    slot
                }
                Lookup::Bypass => continue,
            };
            addresses.push((id, slot));
        }
        Ok((addresses, fills))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prompt_priority_uses_each_session_tail_and_protects_previously_loaded_ranks() {
        let mut cache = Slots::new(2);
        cache.publish(0, 3);
        let policy = PromptRetention {
            tail_rows: vec![false, true, false, true],
            per_layer: 1,
        };
        let sizes = [0, 7, 7, 7];
        let routed = [3, 1, 2, 0, 1, 3, 2, 1];
        assert_eq!(
            cache
                .prompt_order(&routed, None, 2, &sizes, &policy)
                .unwrap(),
            [2, 3]
        );
        let selected = [0, 1, 3, 4, 5, 7];
        let ids: Vec<_> = selected.iter().map(|&i| routed[i as usize]).collect();
        assert_eq!(
            cache
                .prompt_order(&ids, Some(&selected), 2, &sizes, &policy)
                .unwrap(),
            [1, 3]
        );
        assert!(
            cache
                .prompt_order(&[4], Some(&[0]), 2, &sizes, &policy)
                .is_err()
        );
        assert!(
            cache
                .prompt_order(&[1], Some(&[8]), 2, &sizes, &policy)
                .is_err()
        );
    }
    #[test]
    fn seed_plan_and_partial_upload_do_not_expose_unwritten_weights() {
        for seeds in [&[1, 1][..], &[2, 3], &[0, 1], &[3, 5], &[1, 3, 4]] {
            assert!(validate_seeds(seeds, &[0, 2], 2, 5).is_err());
        }
        assert!(validate_seeds(&[1, 3], &[0, 2], 2, 5).is_ok());
        let mut cache = Slots::new(2);
        assert!(
            cache
                .preload(&[1, 3], |_, slot| if slot == 1 {
                    Err("copy failed".into())
                } else {
                    Ok(())
                })
                .is_err()
        );
        assert!(!cache.contains(1) && !cache.contains(3));
        let mut copies = Vec::new();
        cache
            .preload(&[1, 3], |id, slot| {
                copies.push((id, slot));
                Ok(())
            })
            .unwrap();
        assert_eq!(copies, [(1, 0), (3, 1)]);
        cache.resize(3);
        assert_eq!(cache.lookup(4, &[4]), Lookup::Fill(2));
        cache.publish(2, 4);
        assert_eq!(cache.lookup(0, &[0, 3]), Lookup::Fill(0));
        cache.resize(2);
        assert!(cache.contains(3) && !cache.contains(4));
    }
    #[test]
    fn shrinking_discards_only_returned_slots_and_regrowing_starts_empty() {
        let mut cache = Slots::new(1);
        cache.publish(0, 7);
        cache.resize(3);
        cache.publish(1, 8);
        cache.publish(2, 9);
        cache.resize(2);
        cache.resize(3);
        assert_eq!(cache.lookup(7, &[7, 8, 9]), Lookup::Hit(0));
        assert_eq!(cache.lookup(8, &[7, 8, 9]), Lookup::Hit(1));
        assert_eq!(cache.lookup(9, &[7, 8, 9]), Lookup::Fill(2));
    }
    #[test]
    fn protects_late_hits_and_publishes_only_completed_uploads() {
        let mut c = Slots::new(2);
        assert_eq!(c.lookup(4, &[4, 2]), Lookup::Fill(0));
        assert!(!c.contains(4));
        c.publish(0, 4);
        assert!(c.contains(4));
        assert_eq!(c.lookup(2, &[4, 2]), Lookup::Fill(1));
        c.publish(1, 2);
        assert_eq!(c.lookup(7, &[7, 4]), Lookup::Fill(1));
        assert!(!c.contains(2) && !c.contains(7));
        c.publish(1, 7);
        assert_eq!(c.lookup(4, &[7, 4]), Lookup::Hit(0));
        assert_eq!(c.lookup(8, &[8, 4, 7]), Lookup::Bypass);
        assert_eq!(c.lookup(9, &[9, 4]), Lookup::Fill(1)); // simulate a failed upload
        assert_eq!(c.lookup(7, &[7]), Lookup::Fill(1));
        c.publish(1, 7);
        c.clear();
        assert_eq!(c.lookup(4, &[4]), Lookup::Fill(0));
        assert_eq!(Slots::new(0).lookup(4, &[4]), Lookup::Bypass);
    }

    #[test]
    fn joint_rows_protect_peer_hits_and_publish_each_distinct_fill_once() {
        let mut slots = Slots::new(2);
        let sizes = [0, 7, 7, 7, 7];
        let mut writes = Vec::new();
        let first = slots
            .retain_routed(&[0, 2, 2, 1], &sizes, |id, slot| {
                writes.push((id, slot));
                Ok(())
            })
            .unwrap();
        assert_eq!(first, (vec![(2, 0), (1, 1)], 2));
        assert_eq!(writes, first.0);
        let next = slots
            .retain_routed(&[3, 2, 0, 1, 3], &sizes, |_, _| unreachable!())
            .unwrap();
        assert_eq!(next, (vec![(2, 0), (1, 1)], 0));
        assert!(
            slots
                .retain_routed(&[4, 5], &sizes, |_, _| unreachable!())
                .is_err()
        );
        assert!(
            slots
                .retain_routed(&[3, 2], &sizes, |_, _| Err("copy failed".into()))
                .is_err()
        );
        let retry = slots.retain_routed(&[3, 2], &sizes, |_, _| Ok(())).unwrap();
        assert_eq!(retry, (vec![(3, 1), (2, 0)], 1));
    }

    #[test]
    fn sharded_rows_retain_only_gpu_owned_ranks_and_keep_original_wave_indices() {
        use super::super::expert_waves::{plan_staged_selected, selected_ids};

        let mut slots = Slots::new(1);
        let sizes = [0, 12, 12, 12];
        let (initial, _) = slots.retain_routed(&[2], &sizes, |_, _| Ok(())).unwrap();
        assert_eq!(initial, [(2, 0)]);
        let routed = [1, 3, 0, 2, 3, 2, 1, 0];
        let device = [1, 2, 3, 5, 7];
        let selected = selected_ids(&routed, &device).unwrap();
        let (kept, fills) = slots
            .retain_routed(&selected, &sizes, |_, _| unreachable!())
            .unwrap();
        assert_eq!(kept, [(2, 0)]);
        assert_eq!(fills, 0);
        let mut staged = sizes;
        for (id, _) in kept {
            staged[id as usize] = 0;
        }
        let waves = plan_staged_selected(&routed, &device, &staged, 12).unwrap();
        assert_eq!(waves.len(), 1);
        assert_eq!(waves[0].uploads, [(3, 0)]);
        assert_eq!(waves[0].pairs, [2, 7, 3, 5, 1]);
    }
}
