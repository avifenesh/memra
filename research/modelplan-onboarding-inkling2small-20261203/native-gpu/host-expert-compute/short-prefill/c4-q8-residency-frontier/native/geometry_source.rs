pub struct ExpertShards {
    ids: Vec<Vec<u32>>,
    fixed_bytes: Vec<usize>,
    shared_bytes: usize,
    decode_cache_slots: Vec<usize>,
    decode_seed_ids: Option<Vec<Vec<u32>>>,
    decode_slot_bytes: Vec<usize>,
    borrowed_slots: Vec<Vec<usize>>,
}

impl ExpertShards {
    fn new(
        ids: Vec<Vec<u32>>,
        sizes: &[Vec<usize>],
        top: usize,
        budget: usize,
        decode_slots: Vec<usize>,
    ) -> Result<Self, String> {
        if decode_slots.len() != ids.len() {
            return Err("decode cache slots must cover every layer".into());
        }
        if ids.len() != sizes.len() || sizes.is_empty() || top == 0 {
            return Err(
                "expert sharding must cover each physical layer and a positive routing width"
                    .into(),
            );
        }
        let mut fixed_bytes = Vec::with_capacity(ids.len());
        let mut largest_host = 0;
        let mut slot_bytes = Vec::with_capacity(ids.len());
        let mut decode_cache_bytes: usize = 0;
        for (layer, (resident, bank)) in ids.iter().zip(sizes).enumerate() {
            if bank.len() < top || bank.iter().any(|n| *n == 0 || !n.is_multiple_of(4)) {
                return Err(format!("invalid EXL3 storage geometry in layer {layer}"));
            }
            let mut seen = vec![false; bank.len()];
            let mut total: usize = 0;
            for &id in resident {
                let index = id as usize;
                let slot = seen
                    .get_mut(index)
                    .ok_or_else(|| format!("expert {id} outside layer {layer}"))?;
                if std::mem::replace(slot, true) {
                    return Err(format!("duplicate expert {id} in layer {layer}"));
                }
                total = total
                    .checked_add(bank[index])
                    .ok_or("resident expert bytes overflow")?;
            }
            let largest = bank
                .iter()
                .zip(&seen)
                .filter_map(|(&n, &fixed)| (!fixed).then_some(n))
                .max()
                .unwrap_or(0);
            if decode_slots[layer] > bank.len() - resident.len() {
                return Err(format!("too many decode cache slots in layer {layer}"));
            }
            decode_cache_bytes = decode_cache_bytes
                .checked_add(
                    largest
                        .checked_mul(decode_slots[layer])
                        .ok_or("decode slot size overflow")?,
                )
                .ok_or("decode cache size overflow")?;
            slot_bytes.push(largest);
            if resident.len() == bank.len() {
                let table = bank
                    .len()
                    .checked_mul(12 * size_of::<u64>())
                    .ok_or("resident descriptor size overflow")?;
                total = total
                    .checked_add(table)
                    .ok_or("resident expert bytes overflow")?;
            } else {
                largest_host = largest_host.max(largest);
            }
            fixed_bytes.push(total);
        }
        let shared_bytes = largest_host
            .checked_mul(top)
            .ok_or("EXL3 shared upload size overflow")?;
        let needed = fixed_bytes
            .iter()
            .try_fold(
                shared_bytes
                    .checked_add(decode_cache_bytes)
                    .ok_or("EXL3 shard budget overflow")?,
                |a, &b| a.checked_add(b),
            )
            .ok_or("EXL3 shard budget overflow")?;
        if needed > budget {
            return Err(format!(
                "EXL3 residency plus shared upload needs {needed} bytes, budget is {budget}"
            ));
        }
        Ok(Self {
            ids,
            fixed_bytes,
            shared_bytes,
            decode_cache_slots: decode_slots,
            decode_seed_ids: None,
            decode_slot_bytes: slot_bytes,
            borrowed_slots: Vec::new(),
        })
    }
}

pub struct DecodeTier {
    pub offsets: Vec<usize>,
    pub counts: Vec<usize>,
    pub payload: usize,
    pub cumulative_physical: usize,
}
impl DecodeTier {
    fn plan(
        tiers: &[Vec<usize>],
        base: &[usize],
        widths: &[usize],
        cold: &[usize],
        page: Option<usize>,
    ) -> Result<Vec<Self>, String> {
        let mut result = Vec::new();
        let mut previous = base;
        let mut cumulative = 0usize;
        for counts in tiers {
            let page = page
                .filter(|p| *p > 0)
                .ok_or("borrowed decode slots require on-demand full KV")?;
            if counts.len() != base.len() {
                return Err("borrowed decode counts must cover each physical layer".into());
            }
            let mut offsets = Vec::with_capacity(counts.len());
            let mut payload = 0usize;
            for (i, &count) in counts.iter().enumerate() {
                if count < previous[i] || count > cold[i] {
                    return Err(format!("invalid borrowed cache progression at layer {i}"));
                }
                offsets.push(payload);
                payload = (count - previous[i])
                    .checked_mul(widths[i])
                    .and_then(|n| payload.checked_add(n))
                    .ok_or("borrowed cache payload overflow")?;
            }
            if payload == 0 {
                return Err("empty borrowed decode tier".into());
            }
            cumulative = payload
                .div_ceil(page)
                .checked_mul(page)
                .and_then(|n| cumulative.checked_add(n))
                .ok_or("borrowed cache reservation overflow")?;
            result.push(Self {
                offsets,
                counts: counts.clone(),
                payload,
                cumulative_physical: cumulative,
            });
            previous = counts;
        }
        Ok(result)
    }
}

