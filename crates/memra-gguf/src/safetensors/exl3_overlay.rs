//! Apply a verified sparse replacement of complete EXL3 experts to an indexed base checkpoint.
use super::StModel;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

fn check_digest(bytes: &[u8], expected: &Value, name: &str) -> Result<(), String> {
    let actual = format!("{:x}", Sha256::digest(bytes));
    if expected.as_str() != Some(actual.as_str()) {
        return Err(format!("EXL3 overlay digest mismatch for {name}"));
    }
    Ok(())
}

impl StModel {
    /// Release clean file pages touched while authenticating byte-identical expert banks.
    /// The mapped addresses and their backing file descriptors stay valid for later reads.
    #[cfg(target_os = "linux")]
    pub fn release_verified_expert_pages(&self) -> std::io::Result<usize> {
        let mut advised = 0;
        for shard in &self.shards {
            if shard.byte_identical_expert_backing {
                // SAFETY: StShard maps an immutable file read-only. Discarding clean pages
                // refaults identical bytes from the same inode and cannot discard writes.
                unsafe {
                    shard
                        .mmap
                        .unchecked_advise(memmap2::UncheckedAdvice::DontNeed)?
                };
                advised += shard.mmap.len();
            }
        }
        Ok(advised)
    }

    /// The ordinary model index stays authoritative unless the caller supplies a separate,
    /// complete-expert overlay bound to this particular materialized base.
    pub fn open_with_exl3_expert_overlay(
        base: &Path,
        overlay: Option<&Path>,
    ) -> Result<Self, String> {
        let mut model = Self::open(base).map_err(|e| format!("open {}: {e}", base.display()))?;
        let Some(dir) = overlay else { return Ok(model) };
        let read = |p: &Path| fs::read(p).map_err(|e| format!("read {}: {e}", p.display()));
        let manifest: Value =
            serde_json::from_slice(&read(&dir.join("memra-exl3-expert-overlay.json"))?)
                .map_err(|e| format!("EXL3 overlay manifest: {e}"))?;
        // Byte-identical backing also works on a publisher checkpoint without an
        // allocation-provenance file. Every selected physical tensor is compared below.
        let rate = match manifest["format"].as_str() {
            Some("memra-exl3-expert-overlay-v1") => {
                check_digest(
                    &read(&base.join("allocation-provenance.json"))?,
                    &manifest["base_provenance_sha256"],
                    "base allocation",
                )?;
                Some(
                    manifest["target_rate"]
                        .as_u64()
                        .filter(|r| (1..=8).contains(r))
                        .ok_or("invalid overlay trellis rate")?,
                )
            }
            Some("memra-exl3-expert-backing-v1") => {
                check_digest(
                    &read(&base.join("model.safetensors.index.json"))?,
                    &manifest["base_index_sha256"],
                    "base index",
                )?;
                None
            }
            _ => return Err("unrecognized EXL3 expert overlay".into()),
        };
        let index = read(&dir.join("model.safetensors.index.json"))?;
        check_digest(&index, &manifest["index_sha256"], "overlay index")?;
        let index: Value =
            serde_json::from_slice(&index).map_err(|e| format!("EXL3 overlay index: {e}"))?;
        let mut overrides =
            Self::open(dir).map_err(|e| format!("open overlay {}: {e}", dir.display()))?;
        let experts: Vec<[u32; 2]> = serde_json::from_value(manifest["experts"].clone())
            .map_err(|e| format!("EXL3 overlay experts: {e}"))?;
        let unique: BTreeSet<_> = experts.iter().collect();
        if experts.is_empty()
            || unique.len() != experts.len()
            || experts.len().checked_mul(12) != Some(overrides.map.len())
        {
            return Err(
                "EXL3 overlay must contain exactly twelve planes per distinct expert".into(),
            );
        }
        let routes = index["weight_map"]
            .as_object()
            .ok_or("missing overlay weight map")?;
        let files = manifest["shards"]
            .as_object()
            .ok_or("missing overlay shard receipts")?;
        for [layer, expert] in experts {
            let prefix = format!("model.llm.layers.{layer}.mlp.experts.{expert}");
            let (parts, marker) =
                if rate.is_none() && model.info(&format!("{prefix}.w1.mul1")).is_some() {
                    (["w1", "w3", "w2"], "mul1")
                } else {
                    (["gate_proj", "up_proj", "down_proj"], "mcg")
                };
            for part in parts {
                for field in ["suh", "svh", marker, "trellis"] {
                    let name = format!("{prefix}.{part}.{field}");
                    let old = model
                        .info(&name)
                        .ok_or_else(|| format!("base lacks {name}"))?;
                    let new = overrides
                        .info(&name)
                        .ok_or_else(|| format!("overlay lacks {name}"))?;
                    let shapes_match = if let Some(rate) = rate
                        && field == "trellis"
                    {
                        old.shape.len() == 3
                            && new.shape.len() == 3
                            && old.shape[..2] == new.shape[..2]
                            && new.shape[2] == 16 * rate
                    } else {
                        old.shape == new.shape
                    };
                    if old.dtype != new.dtype || !shapes_match {
                        return Err(format!("incompatible overlay tensor {name}"));
                    }
                    if rate.is_none() {
                        let (_, original) = model
                            .raw(&name)
                            .ok_or_else(|| format!("base payload missing for {name}"))?;
                        let (_, backed) = overrides
                            .raw(&name)
                            .ok_or_else(|| format!("backing payload missing for {name}"))?;
                        if original != backed {
                            return Err(format!(
                                "backing tensor differs from base checkpoint: {name}"
                            ));
                        }
                    }
                }
            }
        }
        let mut names = BTreeMap::new();
        for (key, &slot) in &overrides.map {
            let name = routes
                .get(key)
                .and_then(Value::as_str)
                .ok_or("overlay index omitted a physical tensor")?;
            names.entry(slot).or_insert(name);
        }
        if names.len() != files.len() || names.len() != overrides.shards.len() {
            return Err("overlay shard set differs from its receipt".into());
        }
        for (slot, name) in names {
            let record = files.get(name).ok_or("overlay shard receipt missing")?;
            let bytes = &overrides.shards[slot].mmap[..];
            if record["file_bytes"].as_u64() != Some(bytes.len() as u64) {
                return Err(format!("overlay length mismatch for {name}"));
            }
            check_digest(bytes, &record["sha256"], name)?;
        }
        let start = model.shards.len();
        if rate.is_none() {
            for shard in &mut overrides.shards {
                shard.byte_identical_expert_backing = true;
            }
        }
        for (name, slot) in overrides.map {
            model.map.insert(name, start + slot);
        }
        model.shards.extend(overrides.shards);
        Ok(model)
    }
}
