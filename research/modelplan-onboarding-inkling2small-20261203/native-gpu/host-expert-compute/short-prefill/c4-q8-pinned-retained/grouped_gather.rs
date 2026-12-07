//! Measure one host worker-pool submission per expert versus one per same-layer buffer.
use memra_gguf::{
    model_packs::inkling2::exl3::Exl3Expert,
    safetensors::{StModel, exl3::Codebook},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs, hint::black_box, path::Path, time::Instant};

mod copy {
    include!(env!("MEMRA_GATHER_COPY"));
}
mod workers {
    include!(env!("MEMRA_GATHER_POOL"));
}

fn switches() -> u64 {
    let mut r = std::mem::MaybeUninit::<libc::rusage>::uninit();
    assert_eq!(
        unsafe { libc::getrusage(libc::RUSAGE_SELF, r.as_mut_ptr()) },
        0
    );
    unsafe { r.assume_init().ru_nvcsw as u64 }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [manifest, source, output] = args.as_slice() else {
        return Err("expected manifest, source and output".into());
    };
    let metadata = fs::read(manifest)?;
    let fields: Value = serde_json::from_slice(&metadata)?;
    let mut owners = BTreeMap::new();
    let mut shards = BTreeMap::new();
    for (key, spec) in fields["fields"].as_object().ok_or("missing fields")? {
        let file = spec["file"].as_str().ok_or("missing shard")?;
        if !shards.contains_key(file) {
            shards.insert(file, StModel::open(&Path::new(source).join(file))?);
        }
        let raw = shards[file].raw(key).ok_or("missing tensor")?.1;
        assert_eq!(
            format!("{:x}", Sha256::digest(raw)),
            spec["sha256"].as_str().unwrap()
        );
        let (role, _) = key.rsplit_once('.').ok_or("missing field")?;
        let (prefix, _) = role.rsplit_once('.').ok_or("missing role")?;
        if let Some(previous) = owners.insert(prefix, file) {
            assert_eq!(previous, file);
        }
    }
    // The native pinned ring limits one buffer to 64 MiB. Never combine across layers.
    let mut experts = Vec::with_capacity(owners.len());
    for (name, file) in owners {
        let model = &shards[file];
        let project = |role| {
            let key = format!("{name}.{role}");
            let len = |tag| {
                model
                    .raw(&format!("{key}.{tag}"))
                    .map(|(_, v)| v.len() / 2)
                    .ok_or("missing scales")
            };
            model.exl3_projection(&key, len("suh")?, len("svh")?, Codebook::Mul1)
        };
        let (gate, up, down) = (project("w1")?, project("w3")?, project("w2")?);
        let planes = [&gate, &up, &down];
        let size = planes
            .iter()
            .map(|p| p.trellis.len() + p.input_scales.len() + p.output_scales.len())
            .sum::<usize>();
        let key = format!("{name}.w1.trellis");
        let e = Exl3Expert {
            upload_span: model.exl3_expert_span(&key, planes),
            upload_runs: model.exl3_expert_runs(&key, planes),
            gate,
            up,
            down,
        };
        let id = name
            .split('.')
            .nth(3)
            .ok_or("missing layer")?
            .parse::<usize>()?;
        experts.push((id, size, e));
    }
    let mut batches = Vec::new();
    let mut batch_bytes = 0;
    let mut layer = None;
    for &(id, size, ref e) in &experts {
        let (spans, offsets) = e
            .upload_parts(true, true, Some(size))
            .ok_or("missing packed expert")?;
        assert_eq!(spans.iter().map(|s| s.len()).sum::<usize>(), size);
        if layer != Some(id) || batch_bytes + size > 64 << 20 {
            batches.push(Vec::new());
            layer = Some(id);
            batch_bytes = 0;
        }
        batch_bytes += size;
        let fields = [&e.gate, &e.up, &e.down]
            .into_iter()
            .enumerate()
            .flat_map(|(i, p)| {
                [p.trellis, p.input_scales, p.output_scales]
                    .into_iter()
                    .enumerate()
                    .map(move |(j, bytes)| (offsets[i][j], bytes))
            })
            .collect::<Vec<_>>();
        batches
            .last_mut()
            .unwrap()
            .push((size, spans.to_vec(), fields));
    }
    let pool = workers::new_pool(Some("0,1,2,3"))?;
    let mut dest = vec![0xa5u8; (64 << 20) + 128];
    let counts: Vec<_> = batches.iter().map(Vec::len).collect();
    let total: usize = batches.iter().flatten().map(|(s, _, _)| *s).sum();
    let mut runs = Vec::new();
    for (round, grouped) in [
        false, true, false, true, true, false, false, true, true, false,
    ]
    .into_iter()
    .enumerate()
    {
        let mut ns = 0;
        let mut voluntary = 0;
        for i in 0..batches.len() {
            let batch = &batches[if (round / 2) % 2 == 0 {
                i
            } else {
                batches.len() - 1 - i
            }];
            let size = batch.iter().map(|(s, _, _)| s).sum::<usize>();
            let all: Vec<_> = batch
                .iter()
                .flat_map(|(_, spans, _)| spans.iter().copied())
                .collect();
            let data = &mut dest[64..64 + size];
            if round < 2 {
                data.fill(0xa5);
            }
            let before = switches();
            let start = Instant::now();
            if grouped {
                copy::gather_bytes::<false>(&pool, data, &all)?;
            } else {
                let mut offset = 0;
                for (n, spans, _) in batch {
                    copy::gather_bytes::<false>(&pool, &mut data[offset..offset + n], spans)?;
                    offset += n;
                }
            }
            ns += start.elapsed().as_nanos() as u64;
            voluntary += switches() - before;
            black_box(&data);
            if round < 2 {
                let mut at = 0;
                for (n, _, fields) in batch {
                    for (offset, original) in fields {
                        assert_eq!(&data[at + offset..at + offset + original.len()], *original);
                    }
                    at += n;
                }
            }
            assert!(
                dest[..64]
                    .iter()
                    .chain(&dest[(64 << 20) + 64..])
                    .all(|b| *b == 0xa5)
            );
        }
        if round >= 2 {
            runs.push(
                json!({"grouped":grouped,"copy_ns":ns,"effective_GB_s":total as f64/ns as f64,
                             "voluntary_context_switches":voluntary,"reverse":(round/2)%2!=0}),
            );
        }
    }
    let result = json!({"checkpoint":fields["revision"],"manifest_sha256":format!("{:x}",Sha256::digest(metadata)),
                      "verified_experts":counts.iter().sum::<usize>(),"bytes_per_sweep":total,"experts_per_group":counts,
                      "max_pinned_slot_bytes":64<<20,"workers":4,"runs":runs,
                      "scope":"Linux development CPU, ordinary host destination, physical EXL3 fields from one 95-expert corpus. Groups assume same-layer sources already available. Excludes per-expert DMA and buffer lifetime."});
    fs::write(output, serde_json::to_string_pretty(&result)? + "\n")?;
    Ok(())
}
