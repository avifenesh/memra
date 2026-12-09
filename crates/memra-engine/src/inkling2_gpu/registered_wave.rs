//! Page ownership and compact staging for request-selected mixed expert uploads.
use super::{LayerExperts, LayerW, exl3};
use cudarc::driver::{CudaContext, sys};
use memmap2::Mmap;
use memra_gguf::{model_packs::inkling2::exl3::Exl3TextWeights, safetensors::StModel};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    ops::Range,
    sync::Arc,
};

struct Region {
    start: usize,
    end: usize,
    owner: usize,
}

pub(super) struct Pages {
    owners: Vec<Arc<Mmap>>,
    regions: Vec<Region>,
    context: Option<Arc<CudaContext>>,
    registered: usize,
    pub(super) bytes: usize,
}

fn rounded(offset: usize, size: usize, limit: usize, page: usize) -> Result<Range<usize>, String> {
    let end = offset
        .checked_add(size)
        .filter(|&v| v <= limit && size != 0)
        .ok_or("expert source exceeds its owned mapping")?;
    Ok(offset / page * page
        ..end
            .checked_next_multiple_of(page)
            .ok_or("expert page overflow")?)
}

fn merge(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    ranges.sort_unstable_by_key(|r| (r.start, r.end));
    let mut result: Vec<Range<usize>> = Vec::new();
    for r in ranges {
        if let Some(prev) = result.last_mut().filter(|prev| r.start <= prev.end) {
            prev.end = prev.end.max(r.end);
        } else {
            result.push(r);
        }
    }
    result
}

impl Pages {
    /// Resolve only native expert slices inside their actual file mapping. This phase does not touch the payload.
    pub(super) fn configured(
        model: Option<&StModel>,
        weights: &Exl3TextWeights<'_>,
        layers: &[LayerW<'_>],
    ) -> Result<Option<Self>, String> {
        let Some(path) = std::env::var_os("MEMRA_INKLING_EXL3_REGISTRATION_MAP") else {
            return Ok(None);
        };
        let cap =
            std::env::var("MEMRA_INKLING_EXL3_REGISTRATION_GIB").unwrap_or_else(|_| "8".into());
        let cap: usize = cap.parse().map_err(|_| "invalid EXL3 registration GiB")?;
        let file =
            std::fs::File::open(path).map_err(|e| format!("open expert registration map: {e}"))?;
        let spec: serde_json::Value = serde_json::from_reader(std::io::BufReader::new(file))
            .map_err(|e| format!("parse expert registration map: {e}"))?;
        let model = model.ok_or("registered expert uploads require the bound safetensors model")?;
        let width = weights
            .experts
            .first()
            .map(Vec::len)
            .filter(|&n| n > 0)
            .ok_or("empty registered expert bank")?;
        let mut cold = Vec::new();
        for layer in layers {
            let LayerExperts::Paged(cache) = &layer.experts else {
                return Err("registered expert uploads require EXL3 banks".into());
            };
            let row = cache.registration_costs()?;
            if row.len() != width {
                return Err("registration map bank width differs between layers".into());
            }
            cold.extend(row);
        }
        Self::from_map(model, weights, &cold, &spec, cap).map(Some)
    }

    fn from_map(
        model: &StModel,
        weights: &Exl3TextWeights<'_>,
        cold: &[u32],
        spec: &serde_json::Value,
        cap: usize,
    ) -> Result<Self, String> {
        let width = weights
            .experts
            .first()
            .map(Vec::len)
            .filter(|&n| n > 0)
            .ok_or("empty registered expert bank")?;
        if weights.experts.iter().any(|v| v.len() != width)
            || cold.len() != weights.experts.len().saturating_mul(width)
        {
            return Err("registered expert geometry differs".into());
        }
        let budget = cap
            .checked_mul(1 << 30)
            .ok_or("registration budget overflow")?;
        let page = spec["page_bytes"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("missing registration page size")?;
        #[cfg(unix)]
        let native_page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        #[cfg(not(unix))]
        let native_page = 0usize;
        if !page.is_power_of_two() || page != native_page {
            return Err("registration map page size differs from this system".into());
        }
        let tier = &spec["maps"][cap.to_string()];
        let selected = tier["selected_experts"]
            .as_array()
            .ok_or("missing expert registration tier")?;
        let mut hash = Sha256::new();
        for size in cold {
            hash.update(size.to_le_bytes());
        }
        if spec["candidate_sizes_sha256"].as_str() != Some(&format!("{:x}", hash.finalize())) {
            return Err("registration map differs from configured expert placement".into());
        }
        let mut seen = HashSet::new();
        let mut by_map: BTreeMap<usize, (Arc<Mmap>, Vec<Range<usize>>)> = BTreeMap::new();
        for value in selected {
            let id = value
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or("invalid registration expert id")?;
            if cold.get(id).is_none_or(|v| *v == 0) || !seen.insert(id) {
                return Err("registration selected a duplicate, missing or resident expert".into());
            }
            let (layer, expert) = (id / width, id % width);
            let anchor = format!("model.llm.layers.{layer}.mlp.experts.{expert}.w1.trellis");
            let (mmap, _, _, _) = model
                .raw_extent(&anchor)
                .ok_or("missing registered expert mapping")?;
            let base = mmap.as_ptr() as usize;
            if !base.is_multiple_of(page) {
                return Err("expert mapping is not page aligned".into());
            }
            let (owner, ranges) = by_map.entry(base).or_insert_with(|| (mmap, Vec::new()));
            let spans = exl3::gather_sources(&weights.experts[layer][expert])
                .ok_or("registered expert has no native linear upload")?;
            for source in spans {
                let offset = (source.as_ptr() as usize)
                    .checked_sub(base)
                    .ok_or("expert source outside its mapping")?;
                ranges.push(rounded(offset, source.len(), owner.len(), page)?);
            }
        }
        let mut owners = Vec::new();
        let mut regions = Vec::new();
        let mut bytes = 0usize;
        for (base, (owner, ranges)) in by_map {
            for r in merge(ranges) {
                bytes = bytes
                    .checked_add(r.len())
                    .ok_or("registration total overflow")?;
                regions.push(Region {
                    start: base + r.start,
                    end: base
                        .checked_add(r.end)
                        .ok_or("registered address overflow")?,
                    owner: owners.len(),
                });
            }
            owners.push(owner);
        }
        if bytes == 0
            || bytes > budget
            || tier["locked_bytes"].as_u64() != Some(bytes as u64)
            || tier["registration_calls"].as_u64() != Some(regions.len() as u64)
            || regions.windows(2).any(|r| r[0].end > r[1].start)
        {
            return Err("registration geometry differs from the calibrated page budget".into());
        }
        Ok(Self {
            owners,
            regions,
            context: None,
            registered: 0,
            bytes,
        })
    }

    /// Registration is delayed until a requesting stream exists and sparse host weights have been staged.
    pub(super) fn enable(&mut self, ctx: &Arc<CudaContext>) -> Result<(), String> {
        if self.registered == self.regions.len() {
            return Ok(());
        }
        if self.context.is_some() {
            return Err("previous expert page unregistration failed".into());
        }
        ctx.bind_to_thread()
            .map_err(|e| format!("bind expert registration context: {e}"))?;
        self.context = Some(ctx.clone());
        for r in &self.regions {
            // owners keeps each read-only mmap alive, ranges are page-rounded within that VMA and are disjoint.
            let rc = unsafe {
                sys::cuMemHostRegister_v2(
                    r.start as *mut _,
                    r.end - r.start,
                    sys::CU_MEMHOSTREGISTER_READ_ONLY,
                )
            };
            if let Err(err) = rc.result() {
                let done = self.registered;
                self.unregister()?;
                return Err(format!(
                    "register expert range after {done} successful registrations: {err}"
                ));
            }
            self.registered += 1;
        }
        Ok(())
    }

    fn unregister(&mut self) -> Result<(), String> {
        while self.registered > 0 {
            let r = &self.regions[self.registered - 1];
            unsafe { sys::cuMemHostUnregister(r.start as *mut _) }
                .result()
                .map_err(|e| format!("unregister expert range: {e}"))?;
            self.registered -= 1;
        }
        self.context = None;
        Ok(())
    }

    fn direct(&self, span: &[u8]) -> Option<(usize, usize)> {
        let start = span.as_ptr() as usize;
        let r = self.regions.get(
            self.regions
                .partition_point(|r| r.start <= start)
                .checked_sub(1)?,
        )?;
        (start.checked_add(span.len())? <= r.end)
            .then(|| (r.owner, start - self.owners[r.owner].as_ptr() as usize))
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        let Some(ctx) = self.context.clone() else {
            return;
        };
        if ctx
            .bind_to_thread()
            .and_then(|_| ctx.synchronize())
            .is_err()
            || self.unregister().is_err()
        {
            // A failed drain or unregister leaves the driver using the virtual addresses.
            std::mem::forget(std::mem::take(&mut self.owners));
            std::mem::forget(self.context.take());
        }
    }
}

struct CopyRange {
    owner: Option<usize>,
    start: usize,
    len: usize,
}
pub(super) struct Wave<'a> {
    pub(super) staged: Vec<&'a [u8]>,
    pub(super) staged_len: usize,
    copies: Vec<CopyRange>,
}
impl<'a> Wave<'a> {
    pub(super) fn new(pages: &Pages, spans: &[&'a [u8]], payload: usize) -> Result<Self, String> {
        if pages.registered != pages.regions.len() {
            return Err("expert sources are not registered".into());
        }
        let mut result = Self {
            staged: Vec::with_capacity(spans.len()),
            staged_len: 0,
            copies: Vec::with_capacity(spans.len()),
        };
        let mut end = 0usize;
        for &span in spans {
            end = end
                .checked_add(span.len())
                .filter(|&n| n <= payload && !span.is_empty())
                .ok_or("invalid mixed expert wave extent")?;
            let (owner, start) = if let Some((owner, offset)) = pages.direct(span) {
                (Some(owner), offset)
            } else {
                let offset = result.staged_len;
                result.staged_len += span.len();
                result.staged.push(span);
                (None, offset)
            };
            if let Some(previous) = result
                .copies
                .last_mut()
                .filter(|p| p.owner == owner && p.start + p.len == start)
            {
                previous.len += span.len()
            } else {
                result.copies.push(CopyRange {
                    owner,
                    start,
                    len: span.len(),
                });
            }
        }
        if end != payload || result.copies.is_empty() {
            return Err("mixed expert wave payload differs".into());
        }
        Ok(result)
    }
    pub(super) fn sources<'b>(
        &'b self,
        pages: &'b Pages,
        slot: &'b [u8],
    ) -> impl ExactSizeIterator<Item = &'b [u8]> {
        self.copies.iter().map(move |r| {
            let bytes = r
                .owner
                .map_or(slot, |owner| pages.owners[owner].as_ref().as_ref());
            &bytes[r.start..r.start + r.len]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memmap2::MmapMut;

    #[test]
    fn compacted_and_direct_ranges_reconstruct_all_device_offsets() {
        assert_eq!(rounded(4080, 64, 9000, 4096).unwrap(), 0..8192);
        assert!(rounded(9000, 1, 9000, 4096).is_err());
        assert_eq!(
            merge(vec![4096..8192, 0..4096, 12288..16384, 0..4096]),
            [0..8192, 12288..16384]
        );
        let mut map = MmapMut::map_anon(16384).unwrap();
        for (i, byte) in map.iter_mut().enumerate() {
            *byte = (i ^ (i >> 8)) as u8;
        }
        let owner = Arc::new(map.make_read_only().unwrap());
        let base = owner.as_ptr() as usize;
        let mut pages = Pages {
            owners: vec![owner.clone()],
            regions: vec![
                Region {
                    start: base,
                    end: base + 4096,
                    owner: 0,
                },
                Region {
                    start: base + 8192,
                    end: base + 12288,
                    owner: 0,
                },
            ],
            context: None,
            registered: 2,
            bytes: 8192,
        };
        let spans = [
            &owner[8..100],
            &owner[100..200],
            &owner[4070..4120],
            &owner[5000..5007],
            &owner[8201..8250],
        ];
        let gold = spans.concat();
        let wave = Wave::new(&pages, &spans, gold.len()).unwrap();
        assert_eq!(wave.staged_len, 57);
        assert_eq!(wave.copies.len(), 3);
        let compact = wave.staged.concat();
        assert_eq!(
            wave.sources(&pages, &compact)
                .flatten()
                .copied()
                .collect::<Vec<_>>(),
            gold
        );
        assert!(Wave::new(&pages, &spans, gold.len() - 1).is_err());
        pages.registered = 0;
        assert!(Wave::new(&pages, &spans, gold.len()).is_err());
    }

    #[test]
    #[ignore = "requires the research checkpoint, native C8 wave fixture and original semantic config"]
    fn checkpoint_mixed_wave_destinations() {
        let bench =
            std::path::PathBuf::from(std::env::var_os("MEMRA_REGISTERED_TEST_BENCH").unwrap());
        let study =
            std::path::PathBuf::from(std::env::var_os("MEMRA_REGISTERED_TEST_STUDY").unwrap());
        let read = |path: std::path::PathBuf| -> serde_json::Value {
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
        };
        let root = bench.join("combined-memory-backup");
        let q = root.join("q8-256k");
        let model = StModel::open(&root.join("mel-full-source")).unwrap();
        let text = |path| std::fs::read_to_string(path).unwrap();
        let semantic = q.join("mixed-physical/semantic-source");
        let (_, weights) = Exl3TextWeights::from_export(
            &model,
            &text(q.join("pure-mel-q8-package/header-bundle/config.json")),
            &text(semantic.join("config.json")),
            &text(semantic.join("hf_quant_config.json")),
        )
        .unwrap();
        let profile = study.join("prompt-profile");
        let spec = read(profile.join("wide-registration-map.json"));
        let fixture = read(profile.join("mixed-device-fixture.json"));
        let placement = read(study.join("residency-physical.json"));
        let ids = placement["device_resident_ids"].as_array().unwrap();
        let mut costs = Vec::new();
        for (layer, residents) in weights.experts.iter().zip(ids) {
            let resident: HashSet<_> = residents
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            costs.extend(layer.iter().enumerate().map(|(i, e)| {
                if resident.contains(&i) {
                    0
                } else {
                    exl3::bytes(e) as u32
                }
            }));
        }
        let index = read(root.join("mel-full-source/model.safetensors.index.json"));
        let mut files = BTreeMap::new();
        for (name, file) in index["weight_map"].as_object().unwrap() {
            let file = file.as_str().unwrap();
            files
                .entry(file)
                .or_insert_with(|| model.raw_extent(name).unwrap().0);
        }
        for cap in [8, 32, 64] {
            let mut pages = Pages::from_map(&model, &weights, &costs, &spec, cap).unwrap();
            // The CPU replay exercises the native packing plan and does not invoke the CUDA driver.
            pages.registered = pages.regions.len();
            for (case, data) in fixture["cases"].as_object().unwrap() {
                let mut wave_hash = Sha256::new();
                let mut staged = 0;
                let mut extra = 0;
                for wave in data["waves"].as_array().unwrap() {
                    let spans: Vec<&[u8]> = wave
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|part| {
                            let file = part[0].as_str().unwrap();
                            let start = part[1].as_u64().unwrap() as usize;
                            let size = part[2].as_u64().unwrap() as usize;
                            &files[file][start..start + size]
                        })
                        .collect();
                    let shape =
                        Wave::new(&pages, &spans, spans.iter().map(|v| v.len()).sum()).unwrap();
                    let scratch = shape.staged.concat();
                    let mut hash = Sha256::new();
                    for v in shape.sources(&pages, &scratch) {
                        hash.update(v)
                    }
                    wave_hash.update(hash.finalize());
                    staged += scratch.len();
                    extra += shape.copies.len() - 1;
                }
                assert_eq!(
                    format!("{:x}", wave_hash.finalize()),
                    data["gold_sha256"].as_str().unwrap(),
                    "{case} at {cap} GiB"
                );
                let expected = &data["budgets"][cap.to_string()];
                assert_eq!(staged as u64, expected["staged_bytes"].as_u64().unwrap());
                assert_eq!(extra as u64, expected["extra_commands"].as_u64().unwrap());
                println!("{case} cap={cap} staged={staged} extra={extra}");
            }
        }
        costs[0] ^= 1;
        assert!(Pages::from_map(&model, &weights, &costs, &spec, 8).is_err());
    }
}
