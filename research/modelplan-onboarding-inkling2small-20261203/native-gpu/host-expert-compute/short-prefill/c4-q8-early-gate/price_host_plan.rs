//! Time the additional host metadata construction on authenticated expert groups.
#[path = "early_gate.rs"]
mod early_gate;
use std::{collections::HashMap, env, fs, hint::black_box, time::Instant};

fn main() {
    let args: Vec<_> = env::args().collect();
    let bytes = fs::read(&args[1]).unwrap();
    let manifest = fs::read_to_string(&args[2]).unwrap();
    let base = 0x12340000u64;
    let mut ids = Vec::new();
    let mut desc = HashMap::<u32,[u64;12]>::new();
    let mut sizes = HashMap::<u32,[[usize;3];3]>::new();
    let mut fields = Vec::new();
    let mut cursor = 0;
    for line in manifest.lines() {
        let v: Vec<usize> = line.split('\t').map(|x| x.parse().unwrap()).collect();
        let [id, part, field, start, len, bits]: [usize;6] = v.try_into().unwrap();
        assert_eq!(start, cursor);
        cursor += len;
        if field == 0 && part == 0 { ids.push((id as u32,start)); }
        let ds = desc.entry(id as u32).or_default();
        ds[part*4+field] = base + start as u64;
        ds[part*4+3] = bits as u64;
        sizes.entry(id as u32).or_default()[part][field] = len;
        fields.push(&bytes[start..cursor]);
    }
    assert_eq!(cursor,bytes.len());
    assert_eq!(ids.len(),4);
    for count in 2..=4 {
        let end = ids.get(count).map_or(bytes.len(),|(_,start)|*start);
        let original: HashMap<_,_> = ids[..count].iter().map(|(id,_)|(*id,desc[id])).collect();
        let runs: Vec<_> = ids[..count].iter().enumerate().map(|(i,(_,start))| {
            let stop = ids.get(i+1).map_or(bytes.len(),|(_,v)|*v);
            &bytes[*start..stop]
        }).collect();
        for (layout,spans) in [("whole",runs.as_slice()),("fields",&fields[..count*9])] {
            let make = || early_gate::Plan::new(black_box(spans),base,end,black_box(&ids[..count]),black_box(&original),
                |id,part| sizes[&id][part]).unwrap();
            let p = make();
            let packed = p.spans.concat();
            assert_eq!(packed.len(),end);
            for (id,_) in &ids[..count] {
                for part in 0..3 {
                    assert_eq!(original[id][part*4+3],p.descriptors[id][part*4+3]);
                    for field in 0..3 {
                        let n = sizes[id][part][field];
                        let src = (original[id][part*4+field]-base) as usize;
                        let dst = (p.descriptors[id][part*4+field]-base) as usize;
                        assert_eq!(dst >= p.gate_up_bytes, part == 2);
                        assert_eq!(&packed[dst..dst+n],&bytes[src..src+n]);
                    }
                }
            }
            for cycle in 0..8 {
                let begin = Instant::now();
                for _ in 0..10000 { black_box(make()); }
                let elapsed = begin.elapsed().as_nanos();
                if cycle > 0 { println!("{count}\t{layout}\t{cycle}\t{elapsed}\t{}\t{}",p.gate_up_bytes,end); }
            }
        }
    }
}
