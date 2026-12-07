//! Check actual retained-slot byte layout and time CPU preparation on physical EXL3 tensors.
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

fn expert<'a>(model: &'a StModel, prefix: &str) -> Result<Exl3Expert<'a>, String> {
    let make = |role: &str| {
        let key = format!("{prefix}.{role}");
        let dim = |tag: &str| model.raw(&format!("{key}.{tag}")).map(|(_,b)| b.len()/2).ok_or("missing scales");
        model.exl3_projection(&key,dim("suh")?,dim("svh")?,Codebook::Mul1)
    };
    let (gate, up, down) = (make("w1")?, make("w3")?, make("w2")?);
    let key=format!("{prefix}.w1.trellis");
    let planes=[&gate,&up,&down];
    Ok(Exl3Expert{upload_span:model.exl3_expert_span(&key,planes),upload_runs:model.exl3_expert_runs(&key,planes),gate,up,down})
}

fn main() -> Result<(),Box<dyn std::error::Error>> {
    let args:Vec<_>=env::args().skip(1).collect();
    let [manifest, source, output] = args.as_slice() else { return Err("expected manifest, shards and output".into()) };
    let metadata=fs::read(manifest)?;
    let fields:Value=serde_json::from_slice(&metadata)?;
    let mut shards=BTreeMap::new();
    let mut owners=BTreeMap::new();
    for (key,field) in fields["fields"].as_object().unwrap() {
        let name=field["file"].as_str().unwrap();
        if !shards.contains_key(name) {
            shards.insert(name,StModel::open(&Path::new(source).join(name))?);
        }
        let (prefix, _)=key.rsplit_once('.').unwrap();
        let (prefix,_)=prefix.rsplit_once('.').unwrap();
        if let Some(prev)=owners.insert(prefix,name) { assert_eq!(prev,name); }
    }
    let mut experts=Vec::new();
    for (&prefix,&shard) in &owners {
        let model=&shards[shard];
        let e=expert(model,prefix)?;
        let size=[&e.gate,&e.up,&e.down].iter().map(|p|p.trellis.len()+p.input_scales.len()+p.output_scales.len()).sum();
        let (spans,offsets)=e.upload_parts(true,true,Some(size)).ok_or("expert has no exact span selection")?;
        assert_eq!(spans.iter().map(|s|s.len()).sum::<usize>(),size);
        for role in ["w1","w3","w2"] {
            for tag in ["suh","svh","trellis","mul1"] {
                let key=format!("{prefix}.{role}.{tag}");
                let ( _, raw)=model.raw(&key).ok_or("missing reference tensor")?;
                assert_eq!(format!("{:x}",Sha256::digest(raw)),fields["fields"][&key]["sha256"].as_str().unwrap());
            }
        }
        experts.push((prefix,e,offsets,size));
    }
    let max=experts.iter().map(|r|r.3).max().unwrap();
    let mut slots=[vec![0xa5u8;max+128],vec![0xa5u8;max+128]];
    let mut verified=0usize;
    let mut total=0usize;
    let mut arms=BTreeMap::new();
    for cpus in ["0","0,1,2,3","0,1,2,3,4,5,6,7"] {
        let pool=workers::new_pool(Some(cpus))?;
        let mut times=Vec::new();
        for round in 0..8 {
            let start=Instant::now();
            for index in 0..experts.len() {
                let idx=if round%2==0 { index } else { experts.len()-index-1 };
                let (_,e,offsets,size)=&experts[idx];
                let (spans,_)=e.upload_parts(true,true,Some(*size)).unwrap();
                let slot=&mut slots[index%2];
                let dst=&mut slot[64..64+size];
                copy::gather_bytes::<false>(&pool,dst,spans)?;
                black_box(&dst);
                if round==0 {
                    // The GPU descriptor is base plus this offset. Verify its complete physical tensor.
                    for (i,p) in [&e.gate,&e.up,&e.down].into_iter().enumerate() {
                        for (j,field) in [p.trellis,p.input_scales,p.output_scales].into_iter().enumerate() {
                            assert_eq!(&dst[offsets[i][j]..offsets[i][j]+field.len()],field);
                            if cpus=="0" { verified+=1; total+=field.len(); }
                        }
                    }
                    assert!(slot[..64].iter().chain(&slot[max+64..]).all(|&b|b==0xa5));
                }
            }
            if round>0 { times.push(start.elapsed().as_secs_f64()*1000.0); }
        }
        let mut sorted=times.clone();
        sorted.sort_by(f64::total_cmp);
        let median=sorted[sorted.len()/2];
        arms.insert(cpus,json!({"raw_ms":times,"median_ms":median,"gather_GB_s":(total as f64)/(1e6*median)}));
    }
    assert_eq!(verified,experts.len()*9);
    assert_eq!(experts.len(),fields["distinct_experts"].as_u64().unwrap() as usize);
    assert_eq!(total,fields["payload_bytes"].as_u64().unwrap() as usize);
    let evidence=json!({"revision":fields["revision"],"manifest_sha256":format!("{:x}",Sha256::digest(&metadata)),
        "experts":experts.len(),"fields_verified":verified,"payload_bytes":total,"arms":arms,
        "scope":"Exact native source-range selection, two reusable CPU output buffers and production Rayon copy. Alternating sweeps of physical experts on the Linux development host. Timed loops exclude hashes and checks. Ordinary host output memory, without CUDA submission or device memory."});
    fs::write(output,serde_json::to_string_pretty(&evidence)?+"\n")?;
    Ok(())
}
