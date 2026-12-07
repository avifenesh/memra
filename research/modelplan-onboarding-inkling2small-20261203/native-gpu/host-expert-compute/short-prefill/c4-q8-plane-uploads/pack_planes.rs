//! Pack one exact-route group in consumption order and measure time to each ready boundary.
use memra_gguf::{
    model_packs::inkling2::exl3::Exl3Expert,
    safetensors::{StModel, exl3::Codebook},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs, path::Path, time::Instant};

mod copy {
    include!(env!("MEMRA_GATHER_COPY"));
}
mod workers {
    include!(env!("MEMRA_GATHER_POOL"));
}

struct Expert<'a> {
    layer: usize,
    bytes: usize,
    source: Exl3Expert<'a>,
}

struct Layout<'a> {
    spans: Vec<&'a [u8]>,
    fields: Vec<(usize, &'a [u8])>,
    boundaries: Vec<(usize, usize)>,
}

fn layout<'a>(group: &'a [Expert<'a>], mode: &str) -> Result<Layout<'a>, String> {
    let mut plan = Layout {
        spans: Vec::new(),
        fields: Vec::new(),
        boundaries: Vec::new(),
    };
    let mut position = 0;
    if mode == "native" {
        for item in group {
            let e = &item.source;
            let (ranges, offsets) = e
                .upload_parts(true, true, Some(item.bytes))
                .ok_or("no native layout")?;
            plan.spans.extend_from_slice(ranges);
            for (i, plane) in [&e.gate, &e.up, &e.down].into_iter().enumerate() {
                for (j, bytes) in [plane.trellis, plane.input_scales, plane.output_scales]
                    .into_iter()
                    .enumerate()
                {
                    plan.fields.push((position + offsets[i][j], bytes));
                }
            }
            position += item.bytes;
        }
    } else {
        for role in 0..3 {
            for item in group {
                let e = &item.source;
                let p = [&e.gate, &e.up, &e.down][role];
                for bytes in [p.trellis, p.input_scales, p.output_scales] {
                    plan.fields.push((position, bytes));
                    plan.spans.push(bytes);
                    position += bytes.len();
                }
            }
            if (mode == "two" && role == 1) || (mode == "three" && role < 2) {
                plan.boundaries.push((position, plan.spans.len()));
            }
        }
    }
    plan.boundaries.push((position, plan.spans.len()));
    assert_eq!(position, group.iter().map(|e| e.bytes).sum::<usize>());
    Ok(plan)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [manifest, source, output] = args.as_slice() else {
        return Err("expected manifest, source, output".into());
    };
    let metadata = fs::read(manifest)?;
    let receipt: Value = serde_json::from_slice(&metadata)?;
    let mut owners = BTreeMap::new();
    let mut files = BTreeMap::new();
    for (key, spec) in receipt["fields"].as_object().ok_or("missing fields")? {
        let name = spec["file"].as_str().ok_or("missing filename")?;
        if !files.contains_key(name) {
            files.insert(name, StModel::open(&Path::new(source).join(name))?);
        }
        let bytes = files[name].raw(key).ok_or("missing raw field")?.1;
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            spec["sha256"].as_str().unwrap()
        );
        let owner = key.rsplitn(3, '.').nth(2).ok_or("invalid field")?;
        if let Some(prior) = owners.insert(owner, name) {
            assert_eq!(prior, name);
        }
    }
    let mut groups: Vec<Vec<Expert>> = Vec::new();
    let mut size = 0;
    for (name, file) in owners {
        let model = &files[file];
        let project = |part| {
            let key = format!("{name}.{part}");
            let width = |tag| {
                model
                    .raw(&format!("{key}.{tag}"))
                    .map(|(_, v)| v.len() / 2)
                    .ok_or("missing scale")
            };
            model.exl3_projection(&key, width("suh")?, width("svh")?, Codebook::Mul1)
        };
        let (gate, up, down) = (project("w1")?, project("w3")?, project("w2")?);
        let planes = [&gate, &up, &down];
        let bytes = planes
            .iter()
            .map(|p| p.trellis.len() + p.input_scales.len() + p.output_scales.len())
            .sum::<usize>();
        let layer = name.split('.').nth(3).ok_or("missing layer")?.parse()?;
        let key = format!("{name}.w1.trellis");
        let item = Expert {
            layer,
            bytes,
            source: Exl3Expert {
                upload_span: model.exl3_expert_span(&key, planes),
                upload_runs: model.exl3_expert_runs(&key, planes),
                gate,
                up,
                down,
            },
        };
        if groups.last().and_then(|g| g.first()).map(|e| e.layer) != Some(layer)
            || size + bytes > 64 << 20
        {
            groups.push(Vec::new());
            size = 0;
        }
        groups.last_mut().unwrap().push(item);
        size += bytes;
    }
    let modes = ["native", "one", "two", "three"];
    let mut plans = Vec::new();
    for group in &groups {
        plans.push(
            modes
                .iter()
                .map(|m| layout(group, m))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    let pool = workers::new_pool(Some("0,1,2,3"))?;
    let mut arena = vec![0xa5; (64 << 20) + 128];
    let mut runs = Vec::new();
    // Each arm visits each ordinal once in four sweeps, then repeats in reverse.
    let orders = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
    for round in 0..9 {
        for &m in &orders[round % 4] {
            let mut batch_ns = Vec::new();
            for offset in 0..plans.len() {
                let i = if round > 4 {
                    plans.len() - 1 - offset
                } else {
                    offset
                };
                let plan = &plans[i][m];
                let total = plan.boundaries.last().unwrap().0;
                if round == 0 {
                    arena[64..64 + total + 64].fill(0xa5);
                }
                let (mut start, mut first) = (0, 0);
                let mut ns = Vec::new();
                for &(end, last) in &plan.boundaries {
                    let clock = Instant::now();
                    copy::gather_bytes::<false>(
                        &pool,
                        &mut arena[64 + start..64 + end],
                        &plan.spans[first..last],
                    )?;
                    ns.push(clock.elapsed().as_nanos() as u64);
                    (start, first) = (end, last);
                }
                if round == 0 {
                    for &(at, data) in &plan.fields {
                        assert_eq!(&arena[64 + at..64 + at + data.len()], data);
                    }
                    assert!(
                        arena[..64]
                            .iter()
                            .chain(arena[64 + total..64 + total + 64].iter())
                            .all(|b| *b == 0xa5)
                    );
                }
                batch_ns.push(json!({"batch":i,"stages_ns":ns,"phase_bytes":plan.boundaries.iter().map(|v|v.0).collect::<Vec<_>>()}));
            }
            if round > 0 {
                runs.push(
                    json!({"round":round,"mode":modes[m],"reverse":round>4,"batches":batch_ns}),
                );
            }
        }
    }
    let output_data = json!({"checkpoint":receipt["revision"],"manifest_sha256":format!("{:x}",Sha256::digest(metadata)),
        "groups":groups.iter().map(Vec::len).collect::<Vec<_>>(),"bytes":groups.iter().flatten().map(|e|e.bytes).sum::<usize>(),
        "workers":4,"runs":runs,"scope":"Four physical CPU workers on the development host, ordinary host memory. Source fields and all four output layouts checked byte-for-byte. Planning uses known wave membership; measured intervals cover the production gather calls only."});
    fs::write(output, serde_json::to_string_pretty(&output_data)? + "\n")?;
    Ok(())
}
