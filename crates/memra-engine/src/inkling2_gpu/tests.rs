//! Exercise the straight text route through the normal safetensors contract on a small checkpoint.
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{Ckpt, Dev, Head, Route};
use memra_gguf::config::{HfConfig, ModelConfig};
use memra_gguf::model_packs::{for_config, inkling2};
use memra_gguf::model_plan::ExpertActivationMode;
use memra_gguf::safetensors::StModel;
use serde_json::{Value, json};

const TEXT: &[u8] =
    include_bytes!("../../../memra-reference/src/fixtures/inkling2-small-tiny-checkpoint.bin");

#[test]
fn logits_keep_one_row_when_the_whole_tile_fits_shared_scratch() {
    use super::dedicated_logit_words;
    let vocab = 200058;
    assert_eq!(
        dedicated_logit_words(3023, vocab, 32 * vocab).unwrap(),
        vocab
    );
    assert_eq!(
        dedicated_logit_words(3023, vocab, 32 * vocab - 1).unwrap(),
        32 * vocab
    );
    assert_eq!(dedicated_logit_words(3, vocab, 0).unwrap(), 3 * vocab);
    assert_eq!(dedicated_logit_words(1, vocab, 0).unwrap(), vocab);
    assert!(dedicated_logit_words(32, usize::MAX, 0).is_err());
}
#[test]
#[ignore = "requires the sponsored CUDA device"]
fn indexed_expert_sum_matches_dense_weighted_and_unweighted() {
    use super::{dptr, dptr_mut, ffi};
    let dev = Dev::new(0).unwrap();
    let (rows, top, hidden) = (7usize, 8usize, 259usize);
    // Odd channel count exercises the final partial block. Alternating large and small
    // magnitudes expose changes to the accumulation order or accumulation precision.
    let dense: Vec<f32> = (0..rows * top * hidden)
        .map(|i| {
            let rank = (i / hidden) % top;
            let x = (i % 113) as f32 + 0.25;
            match rank {
                0 => 1.0e12,
                2 => -1.0e12,
                4 => x * 0.015625,
                _ => x,
            }
        })
        .collect();
    let weights: Vec<f32> = (0..rows * top)
        .map(|i| ((i * 5 + 3) % 19) as f32 / 19.0)
        .collect();
    let mut permuted = vec![0.0; dense.len()];
    let mut records = Vec::new();
    for row in (0..rows).rev() {
        records.push(row as u32);
        for rank in 0..top {
            let pair = row * top + rank;
            let slot = (pair * 13 + 3) % (rows * top);
            records.push(slot as u32);
            permuted[slot * hidden..(slot + 1) * hidden]
                .copy_from_slice(&dense[pair * hidden..(pair + 1) * hidden]);
        }
    }
    let a = dev.st.clone_htod(&dense).unwrap();
    let b = dev.st.clone_htod(&permuted).unwrap();
    let ordered = dev.st.clone_htod(&records).unwrap();
    let wts = dev.st.clone_htod(&weights).unwrap();
    for weighted in [false, true] {
        let w = if weighted {
            dptr(&wts, &dev.st) as *const f32
        } else {
            std::ptr::null()
        };
        let mut gold = dev.zeros::<f32>(rows * hidden).unwrap();
        let mut checked = dev.zeros::<f32>(rows * hidden).unwrap();
        dev.launched("dense test ranks", unsafe {
            ffi::memra_ink2g_sum(
                dptr(&a, &dev.st) as *const f32,
                w,
                dptr_mut(&mut gold, &dev.st) as *mut f32,
                rows as i32,
                top as i32,
                hidden as i32,
                dev.sp(),
            )
        })
        .unwrap();
        dev.launched("compact test ranks", unsafe {
            ffi::memra_ink2g_sum_indexed(
                dptr(&b, &dev.st) as *const f32,
                w,
                dptr_mut(&mut checked, &dev.st) as *mut f32,
                dptr(&ordered, &dev.st) as *const u32,
                rows as i32,
                top as i32,
                hidden as i32,
                dev.sp(),
            )
        })
        .unwrap();
        let expected = dev.down(&gold, 0, rows * hidden).unwrap();
        let actual = dev.down(&checked, 0, rows * hidden).unwrap();
        for (reference, candidate) in expected.into_iter().zip(actual) {
            assert_eq!(reference.to_bits(), candidate.to_bits());
        }
    }
}

const CONFIG: &str =
    include_str!("../../../memra-reference/src/fixtures/inkling2-small-tiny-config.json");
const QUANT: &str =
    include_str!("../../../memra-reference/src/fixtures/inkling2-small-tiny-quant.json");
const SCHEDULE: &str = include_str!(
    "../../../../research/modelplan-onboarding-inkling2small-20261203/reference-small/schedule.json"
);

#[test]
fn single_decode_rank_limit_preserves_batched_limits_and_accepts_zero() {
    let mut options = super::Exl3ServingOptions::from_environment(false);
    for base in [0, 2, 7] {
        options.host_expert_ranks = base;
        for single in [None, Some(0), Some(3), Some(7)] {
            options.host_single_decode_ranks = single;
            let expected = single.unwrap_or(base);
            assert_eq!(options.decode_host_ranks(1), expected);
            assert_eq!(options.decode_host_ranks(2), base);
            assert_eq!(options.decode_host_ranks(16), base);
            assert_eq!(options.max_host_ranks(), base.max(expected));
        }
    }
}

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_zero_planes(path: &Path, header: BTreeMap<String, Value>, bytes: u64) {
    let mut packed = serde_json::to_vec(&header).unwrap();
    packed.resize(packed.len().next_multiple_of(8), b' ');
    let mut image = (packed.len() as u64).to_le_bytes().to_vec();
    image.extend(packed);
    image.resize(image.len() + bytes as usize, 0);
    fs::write(path, image).unwrap();
}

fn fixture() -> (Fixture, ModelConfig) {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = Fixture(
        std::env::temp_dir().join(format!("inkling2-small-{}-{stamp}", std::process::id())),
    );
    fs::create_dir(&dir.0).unwrap();
    fs::write(dir.0.join("text.safetensors"), TEXT).unwrap();
    let text = StModel::open(&dir.0.join("text.safetensors")).unwrap();
    let mut cfg = ModelConfig::from_hf(&HfConfig::try_parse(CONFIG).unwrap());
    cfg.attach_quant_groups(QUANT).unwrap();
    let mut index: BTreeMap<String, &str> = text
        .names()
        .map(|n| (n.clone(), "text.safetensors"))
        .collect();
    let specs = inkling2::expected_census(&cfg).unwrap();
    // The test fixture supplies zeros for the two contract-owned, unexecuted components.
    // Every text weight comes from the independent oracle fixture.
    for (prefix, file, indexed) in [
        ("model.visual.", "visual.safetensors", true),
        ("mtp.", "mtp.safetensors", false),
    ] {
        let mut header = BTreeMap::new();
        let mut offset = 0;
        for (key, spec) in specs.iter().filter(|(k, _)| k.starts_with(prefix)) {
            let end = offset + spec.n_bytes();
            let name = if indexed {
                index.insert(key.clone(), file);
                key.as_str()
            } else {
                key.strip_prefix(prefix).unwrap()
            };
            header.insert(
                name.to_owned(),
                json!({"dtype":spec.dtype,"shape":spec.shape,"data_offsets":[offset,end]}),
            );
            offset = end;
        }
        assert!(offset > 0);
        write_zero_planes(&dir.0.join(file), header, offset);
    }
    fs::write(
        dir.0.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map":index})).unwrap(),
    )
    .unwrap();
    (dir, cfg)
}

#[test]
fn straight_checkpoint_opens_under_the_full_contract() {
    let (dir, cfg) = fixture();
    let pack = for_config(&cfg).unwrap();
    let plan = pack.compile_plan(&cfg).unwrap();
    Ckpt::open(&dir.0, pack, &cfg, &plan).unwrap();
}

#[test]
#[ignore = "requires an sm_120a GPU"]
fn straight_gpu_prefill_decode_and_graph_replay() {
    let (dir, cfg) = fixture();
    let pack = for_config(&cfg).unwrap();
    let schedule: Value = serde_json::from_str(SCHEDULE).unwrap();
    let ids: Vec<u32> = serde_json::from_value(schedule["input_ids"].clone()).unwrap();
    for mode in [ExpertActivationMode::Float, ExpertActivationMode::Declared] {
        let plan = inkling2::plan_with_expert_activation(&cfg, &[mode; 8]).unwrap();
        let ckpt = Ckpt::open(&dir.0, pack, &cfg, &plan).unwrap();
        let mut route = Route::load(Dev::new(0).unwrap(), &ckpt, &plan, 64, 40).unwrap();
        let all = route.forward(&ids, Head::All, None).unwrap();
        let file = match mode {
            ExpertActivationMode::Float => include_bytes!(
                "../../../memra-reference/src/fixtures/inkling2-small-tiny-float-logits.f32"
            ),
            ExpertActivationMode::Declared => include_bytes!(
                "../../../memra-reference/src/fixtures/inkling2-small-tiny-declared-logits.f32"
            ),
        };
        let gold: Vec<f32> = file
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(all.logits.len(), gold.len());
        assert!(all.logits.iter().all(|x| x.is_finite()));
        let worst = all
            .logits
            .iter()
            .zip(&gold)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let top: Vec<u32> = gold
            .chunks_exact(300)
            .map(|row| {
                row.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .unwrap()
                    .0 as u32
            })
            .collect();
        let wrong = all.argmax.iter().zip(&top).filter(|(a, b)| a != b).count();
        println!("{mode:?} 12000 logits, max_abs={worst:e}, argmax mismatches={wrong}");
        assert_eq!(all.argmax, top);
        let last_tile = (ids.len() - 1) / super::HEAD_ROWS * super::HEAD_ROWS;
        let visible = &all.logits[last_tile * 300..(last_tile + 1) * 300];
        assert_eq!(route.last_logits().unwrap(), visible);
        route.forward(&ids[..1], Head::None, None).unwrap();
        assert_eq!(route.last_logits().unwrap(), visible);
        assert!(
            worst <= 1e-3,
            "{mode:?} exceeds the GPU probe's absolute logit band"
        );
        route.reset().unwrap();
        let split: Vec<f32> = ids
            .chunks(5)
            .flat_map(|part| route.forward(part, Head::All, None).unwrap().logits)
            .collect();
        assert_eq!(all.logits, split);
        route.reset().unwrap();
        let decoded: Vec<u32> = ids
            .iter()
            .map(|id| {
                route
                    .forward(std::slice::from_ref(id), Head::LastArgmax, None)
                    .unwrap()
                    .argmax[0]
            })
            .collect();
        assert_eq!(all.argmax, decoded);
        assert!(route.graph_steps.get() > 0);
        println!("{mode:?} replayed {} CUDA graphs", route.graph_steps.get());
    }
}
