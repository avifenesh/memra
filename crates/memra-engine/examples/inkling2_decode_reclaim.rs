//! Exercise real cache reclamation on a tiny exported model. The position jumps price and write
//! isolated KV rows. Only ordinary consecutive histories are compared to the independent oracle.
use memra_engine::inkling2_gpu::{CallOut, Dev, Head, Route};
use memra_gguf::model_packs::inkling2::exl3::Exl3TextWeights;
use memra_gguf::safetensors::StModel;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{error::Error, fs, path::PathBuf};

fn check(out: &CallOut, oracle: &[f32], positions: &[usize]) -> Result<String, Box<dyn Error>> {
    assert_eq!(out.logits.len(), 300 * positions.len());
    let mut sha = Sha256::new();
    for (head, &pos) in out.logits.chunks_exact(300).zip(positions) {
        for (&v, &reference) in head.iter().zip(&oracle[pos * 300..(pos + 1) * 300]) {
            assert!(v.is_finite() && (v - reference).abs() <= 1e-3);
            sha.update(v.to_le_bytes());
        }
    }
    Ok(format!("{:x}", sha.finalize()))
}

fn main() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(std::env::args_os().nth(1).ok_or("missing tiny fixture")?);
    let candidate = root.join("candidate");
    let model = StModel::open_with_exl3_expert_overlay(&candidate, None)?;
    let (_, weights) = Exl3TextWeights::from_export(
        &model,
        &fs::read_to_string(candidate.join("config.json"))?,
        &fs::read_to_string(root.join("source/config.json"))?,
        &fs::read_to_string(root.join("source/hf_quant_config.json"))?,
    )?;
    let tokens: Vec<u32> = serde_json::from_slice(&fs::read(root.join("tokens.json"))?)?;
    let oracle: Vec<f32> = fs::read(root.join("oracle.f32"))?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut route =
        Route::load_exl3_mapped(Dev::new(0)?, &weights, 262144, 8, 4 << 20, Some(&model))?;
    route.add_session_contexts(&[17])?;
    let base = route.exl3_decode_cache_bytes();
    let logical = route.allocated_session_state_bytes();
    let mut borrowed = vec![route.borrowed_decode_bytes()];
    let mut backed = vec![route.backed_session_state_bytes()];
    let mut heads = vec![check(
        &route.forward(&tokens[..1], Head::All, None)?,
        &oracle,
        &[0],
    )?];
    borrowed.push(route.borrowed_decode_bytes());
    backed.push(route.backed_session_state_bytes());
    route.select_session(1)?;
    let (positions, both) =
        route.decode_sessions_expert_major(&[(0, tokens[1]), (1, tokens[0])], true, true)?;
    assert_eq!(positions, [1, 0]);
    heads.push(check(&both, &oracle, &[1, 0])?);
    borrowed.push(route.borrowed_decode_bytes());
    backed.push(route.backed_session_state_bytes());
    // The tiny Q8 global plane stores 34 bytes per row. Jump the primary's next write across
    // one page, then two, then up to the final row. Keep the actual peer history unchanged.
    let page = 2usize << 20;
    for next in [page / 34, 2 * page / 34, 262143] {
        route.select_session(0)?;
        route.position = next as u64;
        route.select_session(1)?;
        let (positions, _) = route.decode_sessions(&[(0, tokens[0])], false)?;
        assert_eq!(positions, [next as u64]);
        borrowed.push(route.borrowed_decode_bytes());
        backed.push(route.backed_session_state_bytes());
    }
    heads.push(check(
        &route.forward(&tokens[1..2], Head::All, None)?,
        &oracle,
        &[1],
    )?);
    route.select_session(0)?;
    route.reset()?;
    heads.push(check(
        &route.forward(&tokens[..1], Head::All, None)?,
        &oracle,
        &[0],
    )?);
    borrowed.push(route.borrowed_decode_bytes());
    backed.push(route.backed_session_state_bytes());
    let global_plane_bytes = 262144usize * 34;
    let full_primary =
        logical[0] + 8 * (global_plane_bytes.next_multiple_of(page) - global_plane_bytes);
    assert!(
        borrowed
            .iter()
            .zip(&backed)
            .all(|(b, s)| b + s[0] <= full_primary && s[1] == logical[1])
    );
    assert!(backed[5][0] == full_primary && backed[6][0] < backed[5][0]);
    assert_eq!(
        route.exl3_decode_cache_bytes(),
        base + route.borrowed_decode_bytes()
    );
    println!(
        "{}",
        json!({"heads": heads, "borrowed_bytes": borrowed, "base_cache_bytes": base,
        "logical_session_bytes": logical, "backed_session_bytes": backed,
        "jumped_write_positions": [page/34, 2*page/34, 262143], "peer_history_checked": true})
    );
    Ok(())
}
