//! Borrow the four stored planes of an EXL3 linear projection from indexed safetensors.
use super::StModel;
pub use memra_quant::exl3::Codebook;
use memra_quant::exl3::project;
pub use memra_quant::exl3::{butterfly, decode_embedding_ring, reconstruct_mul1};

/// The rotations operate on 128-channel blocks. The checkpoint may pad a logical dimension.
pub struct Exl3Projection<'a> {
    pub codebook: Codebook,
    pub inputs: usize,
    pub outputs: usize,
    pub bits: usize,
    pub trellis: &'a [u8],
    pub input_scales: &'a [u8],
    pub output_scales: &'a [u8],
}

/// A single proven range in one checkpoint mapping. Offsets are ordered trellis, input scales, output scales.
#[derive(Clone, Copy)]
pub struct Exl3ExpertSpan<'a> {
    pub bytes: &'a [u8],
    pub offsets: [[usize; 3]; 3],
    /// Open backing inode and absolute offset, when a byte-identical expert shard was verified.
    pub backing: Option<(&'a std::fs::File, u64)>,
}

/// Exact adjacent source ranges. Offsets refer to their concatenation on the device.
pub struct Exl3ExpertRuns<'a> {
    pub ranges: Box<[&'a [u8]]>,
    pub offsets: [[usize; 3]; 3],
}

fn expert_runs<'a>(
    shard: &'a [u8],
    projections: [&Exl3Projection<'_>; 3],
) -> Option<Exl3ExpertRuns<'a>> {
    let mut fields = [(0, 0, 0, 0); 9];
    for (row, p) in projections.iter().enumerate() {
        for (field, data) in [p.trellis, p.input_scales, p.output_scales]
            .iter()
            .enumerate()
        {
            let begin = (data.as_ptr() as usize).checked_sub(shard.as_ptr() as usize)?;
            let end = begin.checked_add(data.len())?;
            if begin == end || end > shard.len() {
                return None;
            }
            fields[row * 3 + field] = (begin, end, row, field);
        }
    }
    fields.sort_unstable();
    let mut offsets = [[0; 3]; 3];
    let mut destination = 0usize;
    let mut ranges = Vec::new();
    let mut first = fields[0].0;
    let mut last = first;
    for (begin, end, row, field) in fields {
        if begin < last || !destination.is_multiple_of(if field == 0 { 4 } else { 2 }) {
            return None;
        }
        if begin != last {
            ranges.push(&shard[first..last]);
            first = begin;
        }
        offsets[row][field] = destination;
        destination += end - begin;
        last = end;
    }
    ranges.push(&shard[first..last]);
    (ranges.len() < fields.len()).then(|| Exl3ExpertRuns {
        ranges: ranges.into_boxed_slice(),
        offsets,
    })
}

fn expert_span<'a>(
    shard: &'a [u8],
    projections: [&Exl3Projection<'_>; 3],
) -> Option<Exl3ExpertSpan<'a>> {
    let base = shard.as_ptr() as usize;
    let mut offsets = [[0; 3]; 3];
    let mut first = usize::MAX;
    let mut last = 0;
    let mut payload = 0usize;
    for (row, projection) in projections.iter().enumerate() {
        for (field, bytes) in [
            projection.trellis,
            projection.input_scales,
            projection.output_scales,
        ]
        .into_iter()
        .enumerate()
        {
            let start = (bytes.as_ptr() as usize).checked_sub(base)?;
            let end = start.checked_add(bytes.len())?;
            if bytes.is_empty() || end > shard.len() {
                return None;
            }
            offsets[row][field] = start;
            first = first.min(start);
            last = last.max(end);
            payload = payload.checked_add(bytes.len())?;
        }
    }
    // The three codebook identifiers may sit between planes. Never copy unrelated large ranges.
    if (last - first).checked_sub(payload)? > 3 * size_of::<u32>() {
        return None;
    }
    for row in &mut offsets {
        for (field, offset) in row.iter_mut().enumerate() {
            *offset -= first;
            if !offset.is_multiple_of(if field == 0 { 4 } else { 2 }) {
                return None;
            }
        }
    }
    Some(Exl3ExpertSpan {
        bytes: &shard[first..last],
        offsets,
        backing: None,
    })
}

impl StModel {
    pub fn exl3_expert_runs(
        &self,
        anchor: &str,
        projections: [&Exl3Projection<'_>; 3],
    ) -> Option<Exl3ExpertRuns<'_>> {
        let shard = self.shards.get(*self.map.get(anchor)?)?;
        expert_runs(&shard.mmap, projections)
    }

    /// Return the combined source bytes only if both adjacent slices lie in one owned mmap.
    pub fn join_exl3_uploads(&self, first: &[u8], next: &[u8]) -> Option<&[u8]> {
        let start = first.as_ptr() as usize;
        if first.is_empty()
            || next.is_empty()
            || start.checked_add(first.len())? != next.as_ptr() as usize
        {
            return None;
        }
        let length = first.len().checked_add(next.len())?;
        self.shards.iter().find_map(|shard| {
            let offset = start.checked_sub(shard.mmap.as_ptr() as usize)?;
            shard.mmap.get(offset..offset.checked_add(length)?)
        })
    }

    /// Coalesce only when every bound plane is inside the same mmap and has a CUDA-aligned offset.
    pub fn exl3_expert_span(
        &self,
        anchor: &str,
        projections: [&Exl3Projection<'_>; 3],
    ) -> Option<Exl3ExpertSpan<'_>> {
        let shard = self.shards.get(*self.map.get(anchor)?)?;
        let mut span = expert_span(&shard.mmap, projections)?;
        if shard.byte_identical_expert_backing {
            let start = (span.bytes.as_ptr() as usize).checked_sub(shard.mmap.as_ptr() as usize)?;
            span.backing = Some((&shard.file, u64::try_from(start).ok()?));
        }
        Some(span)
    }
}

impl Exl3Projection<'_> {
    /// CPU reference using the same mapped bytes an expert upload would consume.
    pub fn project_reference(&self, input: &[f64]) -> Result<Vec<f64>, &'static str> {
        if input.len() != self.inputs {
            return Err("EXL3 projection input length differs from the logical matrix");
        }
        let scales = |raw: &[u8]| -> Vec<u16> {
            raw.chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect()
        };
        let su = scales(self.input_scales);
        let sv = scales(self.output_scales);
        let mut padded = input.to_vec();
        padded.resize(su.len(), 0.0);
        let mut output = project(self.codebook, self.trellis, self.bits, &su, &sv, &padded)?;
        output.truncate(self.outputs);
        Ok(output)
    }
}

impl StModel {
    /// Bind a four-plane MCG projection by logical weight name and plan dimensions.
    /// The scales and weight tiles remain backed by their mappings across shard boundaries.
    pub fn exl3_mcg(
        &self,
        name: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<Exl3Projection<'_>, String> {
        self.exl3_projection(name, inputs, outputs, Codebook::Mcg)
    }

    /// Bind the exact codebook marker, trellis and both scales for this projection.
    pub fn exl3_projection(
        &self,
        name: &str,
        inputs: usize,
        outputs: usize,
        codebook: Codebook,
    ) -> Result<Exl3Projection<'_>, String> {
        let padded = |n: usize| {
            n.checked_next_multiple_of(128)
                .filter(|n| *n > 0)
                .ok_or_else(|| format!("{name}: invalid EXL3 matrix dimension {n}"))
        };
        let k = padded(inputs)? as u64;
        let n = padded(outputs)? as u64;
        let plane = |suffix: &str, dtype: &str, shape: &[u64]| {
            let key = format!("{name}.{suffix}");
            let (info, bytes) = self
                .raw(&key)
                .ok_or_else(|| format!("missing EXL3 plane {key}"))?;
            if info.dtype != dtype || info.shape != shape {
                return Err(format!(
                    "{key}: expected {dtype} {shape:?}, found {} {:?}",
                    info.dtype, info.shape
                ));
            }
            Ok(bytes)
        };
        let key = format!("{name}.trellis");
        let info = self
            .info(&key)
            .ok_or_else(|| format!("missing EXL3 trellis {key}"))?;
        let words = *info
            .shape
            .get(2)
            .ok_or_else(|| format!("{key}: trellis requires three axes"))?;
        if !(16..=128).contains(&words) || !words.is_multiple_of(16) {
            return Err(format!("{key}: unsupported integer packing width {words}"));
        }
        let (suffix, multiplier) = codebook.marker();
        if plane(suffix, "I32", &[])? != multiplier.to_le_bytes() {
            return Err(format!("{name}: unrecognized {suffix} codebook multiplier"));
        }
        Ok(Exl3Projection {
            codebook,
            inputs,
            outputs,
            bits: (words / 16) as usize,
            trellis: plane("trellis", "I16", &[k / 16, n / 16, words])?,
            input_scales: plane("suh", "F16", &[k])?,
            output_scales: plane("svh", "F16", &[n])?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memra_quant::exl3::MCG_MULTIPLIER;
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn upload_runs_reconstruct_each_plane_and_exclude_gaps() {
        let data: [u8; 96] = std::array::from_fn(|i| i as u8);
        let plane = |raw: usize, scales: usize| Exl3Projection {
            codebook: Codebook::Mul1,
            inputs: 1,
            outputs: 1,
            bits: 3,
            trellis: &data[raw..raw + 8],
            input_scales: &data[scales..scales + 2],
            output_scales: &data[scales + 2..scales + 4],
        };
        let (gate, up, down) = (plane(48, 8), plane(64, 16), plane(56, 12));
        let p = [&gate, &up, &down];
        let runs = expert_runs(&data, p).unwrap();
        assert_eq!(&*runs.ranges, &[&data[8..20], &data[48..72]]);
        let packed = runs.ranges.concat();
        for (i, plane) in p.iter().enumerate() {
            for (j, source) in [plane.trellis, plane.input_scales, plane.output_scales]
                .iter()
                .enumerate()
            {
                let offset = runs.offsets[i][j];
                assert_eq!(&packed[offset..offset + source.len()], *source);
            }
        }
        assert!(expert_runs(&data[10..], p).is_none());
        assert!(expert_runs(&data, [&gate, &gate, &down]).is_none());
    }

    #[test]
    fn upload_span_preserves_plane_offsets_and_rejects_unrelated_ranges() {
        let mapping = [0u8; 192];
        let plane = |at: usize| Exl3Projection {
            codebook: Codebook::Mcg,
            inputs: 1,
            outputs: 1,
            bits: 2,
            input_scales: &mapping[at..at + 2],
            output_scales: &mapping[at + 2..at + 4],
            trellis: &mapping[at + 8..at + 20],
        };
        let gate = plane(23);
        let up = plane(43);
        let down = plane(3);
        let span = expert_span(&mapping, [&gate, &up, &down]).unwrap();
        assert_eq!(span.bytes.as_ptr(), mapping[3..].as_ptr());
        assert_eq!(span.bytes.len(), 60);
        assert_eq!(span.offsets, [[28, 20, 22], [48, 40, 42], [8, 0, 2]]);
        assert!(expert_span(&mapping, [&plane(100), &up, &down]).is_none());
        assert!(expert_span(&mapping[4..], [&gate, &up, &down]).is_none());
        assert!(expert_span(&mapping, [&plane(24), &up, &down]).is_none());
    }

    fn synthetic(suffix: &str, multiplier: u32, bits: usize) -> StModel {
        let mut header = BTreeMap::new();
        let mut bytes = Vec::new();
        let mut push = |key: &str, dtype: &str, shape: Vec<usize>, data: Vec<u8>| {
            let begin = bytes.len();
            bytes.extend(data);
            header.insert(
                key.to_owned(),
                json!({"dtype":dtype,"shape":shape,"data_offsets":[begin,bytes.len()]}),
            );
        };
        push(
            "w.trellis",
            "I16",
            vec![8, 16, 16 * bits],
            vec![1; 8 * 16 * 32 * bits],
        );
        push(
            &format!("w.{suffix}"),
            "I32",
            vec![],
            multiplier.to_le_bytes().into(),
        );
        push("w.suh", "F16", vec![128], [0, 60].repeat(128));
        push("w.svh", "F16", vec![256], [0, 60].repeat(256));
        let data = Value::from_iter(header).to_string();
        let mut image = (data.len() as u64).to_le_bytes().to_vec();
        image.extend(data.as_bytes());
        image.extend(bytes);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("memra-exl3-{}-{stamp}", std::process::id()));
        fs::write(&path, image).unwrap();
        let model = StModel::open(&path).unwrap();
        fs::remove_file(path).unwrap();
        model
    }

    #[test]
    fn combines_only_adjacent_bytes_inside_this_model() {
        let model = synthetic("mcg", MCG_MULTIPLIER, 2);
        let plane = model.exl3_mcg("w", 128, 256).unwrap().trellis;
        let adjacent = model
            .join_exl3_uploads(&plane[..64], &plane[64..128])
            .unwrap();
        assert_eq!(adjacent.as_ptr(), plane.as_ptr());
        assert_eq!(adjacent.len(), 128);
        assert!(
            model
                .join_exl3_uploads(&plane[..64], &plane[63..128])
                .is_none()
        );
        assert!(
            model
                .join_exl3_uploads(&plane[..64], &plane[65..128])
                .is_none()
        );
        let foreign = [0_u8; 128];
        assert!(
            model
                .join_exl3_uploads(&foreign[..64], &foreign[64..])
                .is_none()
        );
    }

    #[test]
    fn mul1_binding_requires_its_own_marker_and_preserves_padded_extents() {
        let (suffix, multiplier) = Codebook::Mul1.marker();
        let model = synthetic(suffix, multiplier, 3);
        assert!(model.exl3_mcg("w", 128, 256).is_err());
        assert!(
            synthetic(suffix, MCG_MULTIPLIER, 3)
                .exl3_projection("w", 128, 256, Codebook::Mul1)
                .is_err()
        );
        let plane = model.exl3_projection("w", 95, 193, Codebook::Mul1).unwrap();
        let mut padded = vec![1.0; 95];
        padded.resize(128, 0.0);
        let unit = 0x3c00;
        let expected = project(
            Codebook::Mul1,
            plane.trellis,
            3,
            &[unit; 128],
            &[unit; 256],
            &padded,
        )
        .unwrap();
        assert_eq!(
            plane.project_reference(&padded[..95]).unwrap(),
            &expected[..193]
        );
    }

    #[test]
    fn padded_projection_preserves_logical_extents_and_checks_its_codebook() {
        let model = synthetic("mcg", MCG_MULTIPLIER, 2);
        let padded = model.exl3_mcg("w", 128, 256).unwrap();
        let logical = model.exl3_mcg("w", 95, 193).unwrap();
        let x: Vec<f64> = (0..95).map(|i| (i % 13) as f64).collect();
        let mut xpad = x.clone();
        xpad.resize(128, 0.0);
        assert_eq!(
            padded.project_reference(&xpad).unwrap()[..193],
            logical.project_reference(&x).unwrap()
        );
        assert!(logical.project_reference(&xpad).is_err());
        assert!(model.exl3_mcg("w", 192, 256).is_err());
        assert!(model.exl3_mcg("w", 0, 256).is_err());
        assert!(model.exl3_mcg("w", usize::MAX, 256).is_err());
        assert!(synthetic("mcg", 1, 2).exl3_mcg("w", 128, 256).is_err());
        assert!(
            synthetic("mcg", MCG_MULTIPLIER, 9)
                .exl3_mcg("w", 128, 256)
                .is_err()
        );
    }
}
