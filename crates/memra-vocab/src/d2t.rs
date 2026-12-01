//! FR-Spec `d2t` (draft-to-target) vocabulary rank tables: GGUF v3 + `.txt` sidecar writer,
//! strict parser, boot-time validator, host row gatherer, and container reader.
//!
//! Shared by `frspec-rank` (corpus tokenize), `frspec-owngen` (model-own generations), and
//! `memra-engine` (MTP and DFlash2 trimmed draft heads). Trim tables are model-family vocabulary
//! artifacts and must always be derived per model family.

use std::io::Write;

use memra_gguf::{GgmlType, GgufFile};

/// Write `<path>` as a 1-tensor GGUF (`d2t` i32 [n]) plus a `<path>.txt` sidecar
/// (one id per line, rank order).
pub fn write_d2t(path: &str, d2t: &[i32]) -> std::io::Result<()> {
    let mut out = std::fs::File::create(path)?;
    out.write_all(b"GGUF")?;
    out.write_all(&3u32.to_le_bytes())?; // version
    out.write_all(&1u64.to_le_bytes())?; // n_tensors
    out.write_all(&1u64.to_le_bytes())?; // n_kv
    let k = b"general.alignment";
    out.write_all(&(k.len() as u64).to_le_bytes())?;
    out.write_all(k)?;
    out.write_all(&4u32.to_le_bytes())?; // GGUF_TYPE_UINT32
    out.write_all(&32u32.to_le_bytes())?;
    let name = b"d2t";
    out.write_all(&(name.len() as u64).to_le_bytes())?;
    out.write_all(name)?;
    out.write_all(&1u32.to_le_bytes())?; // n_dims
    out.write_all(&(d2t.len() as u64).to_le_bytes())?;
    out.write_all(&26u32.to_le_bytes())?; // GGML_TYPE_I32
    out.write_all(&0u64.to_le_bytes())?; // offset
    let pos = out.metadata()?.len();
    let pad = (32 - (pos % 32)) % 32;
    out.write_all(&vec![0u8; pad as usize])?;
    for v in d2t {
        out.write_all(&v.to_le_bytes())?;
    }
    let mut tf = std::fs::File::create(format!("{path}.txt"))?;
    for v in d2t {
        writeln!(tf, "{v}")?;
    }
    Ok(())
}

/// Rank ids by count descending (id-ascending tiebreak, deterministic) and take the top `n`,
/// padding with ascending unseen ids (cover slots that the draft never proposes).
pub fn rank_top_n(counts: &[u64], n: usize) -> Vec<i32> {
    let mut idx: Vec<u32> = (0..counts.len() as u32).collect();
    idx.sort_by(|&a, &b| counts[b as usize].cmp(&counts[a as usize]).then(a.cmp(&b)));
    idx[..n.min(counts.len())]
        .iter()
        .map(|&i| i as i32)
        .collect()
}

/// Strict parser for a `.txt` ranks file: one token id per line in rank order.
///
/// Blank lines are skipped; any non-numeric line refuses by line number rather than silently
/// dropping corrupted rows and booting a shorter trim list.
pub fn parse_ranks_txt_strict(text: &str, what: &str) -> Result<Vec<u32>, String> {
    let mut out: Vec<u32> = Vec::new();
    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let id = line.parse::<u32>().map_err(|_| {
            format!(
                "{what}: line {} is not a token id ({line:?}); a ranks .txt is one integer id \
                 per line in rank order",
                lineno + 1
            )
        })?;
        out.push(id);
    }
    Ok(out)
}

/// Boot-time admission of a ranks list against the head it indexes: non-empty, no duplicate id,
/// every id `< n_vocab`, and no wider than `n_vocab`. Refuses by name on violation.
pub fn validate_ranks(d2t: &[u32], n_vocab: usize, what: &str) -> Result<(), String> {
    if d2t.is_empty() {
        return Err(format!(
            "{what}: the ranks artifact yields an EMPTY id list"
        ));
    }
    if d2t.len() > n_vocab {
        return Err(format!(
            "{what}: {} ranks for a {n_vocab}-row head: a ranks list wider than the vocabulary \
             was minted for a different model",
            d2t.len()
        ));
    }
    if let Some(&bad) = d2t.iter().find(|&&t| t as usize >= n_vocab) {
        return Err(format!(
            "{what}: token id {bad} >= head rows {n_vocab}: the ranks artifact was minted for a \
             different vocabulary (wrong-model file refused at boot)"
        ));
    }
    let mut seen = vec![false; n_vocab];
    for &t in d2t {
        if seen[t as usize] {
            return Err(format!(
                "{what}: token id {t} appears more than once: a ranks list is a set of distinct \
                 ids in rank order"
            ));
        }
        seen[t as usize] = true;
    }
    Ok(())
}

/// Gather host head rows in rank order: concatenates `rows[t*row_bytes..(t+1)*row_bytes]` for
/// each `t` in `d2t`. Quantized rows are independent, so row gather preserves exact bytes.
pub fn gather_rows(rows: &[u8], row_bytes: usize, d2t: &[u32]) -> Vec<u8> {
    let mut gathered = Vec::with_capacity(d2t.len() * row_bytes);
    for &t in d2t {
        let off = t as usize * row_bytes;
        gathered.extend_from_slice(&rows[off..off + row_bytes]);
    }
    gathered
}

/// Canonical GGUF tensor name for a NextN/MTP block's own trimmed or untrimmed LM head.
pub fn trim_own_head_name(n_trunk: usize) -> String {
    format!("blk.{n_trunk}.nextn.shared_head_head.weight")
}

/// Read a `MEMRA_FRSPEC_TRIM` `d2t` rank artifact: either a `.txt` sidecar (strict one id per
/// line) or a GGUF container holding a `d2t` tensor (`I32` or `I64`).
pub fn read_d2t(path: &str) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    Ok(if path.ends_with(".txt") {
        let text = std::fs::read_to_string(path)?;
        parse_ranks_txt_strict(&text, &format!("MEMRA_FRSPEC_TRIM={path}"))?
    } else {
        let tg = GgufFile::open(path)?;
        let d2t_t = tg
            .find("d2t")
            .expect("MEMRA_FRSPEC_TRIM file has no d2t tensor");
        let d2t_bytes = tg.tensor_data(d2t_t);
        match d2t_t.ggml_type {
            GgmlType::I32 => d2t_bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32)
                .collect(),
            GgmlType::I64 => d2t_bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32)
                .collect(),
            other => panic!("d2t must be I32/I64, got {other:?}"),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_top_n_breaks_ties_by_ascending_id() {
        let counts = [10u64, 50, 50, 0, 5];
        assert_eq!(rank_top_n(&counts, 4), vec![1, 2, 0, 4]);
        assert_eq!(rank_top_n(&counts, 10), vec![1, 2, 0, 4, 3]);
    }

    #[test]
    fn strict_parse_skips_blank_lines_and_refuses_anything_else() {
        let ok = parse_ranks_txt_strict("5\n\n 7 \n0\n", "t").unwrap();
        assert_eq!(ok, vec![5, 7, 0]);
        assert_eq!(parse_ranks_txt_strict("5\n7", "t").unwrap(), vec![5, 7]);
        for bad in ["id\n5\n", "5\n-1\n", "5\n7.0\n", "# ranks\n5\n", "5 7\n"] {
            let err = parse_ranks_txt_strict(bad, "t").unwrap_err();
            assert!(err.contains("is not a token id"), "{bad:?} -> {err}");
        }
        assert!(parse_ranks_txt_strict("", "t").unwrap().is_empty());
    }

    #[test]
    fn validate_refuses_empty_oob_duplicate_and_wider_than_vocab() {
        assert!(validate_ranks(&[3, 1, 0], 4, "t").is_ok());
        assert!(validate_ranks(&[3, 1, 0, 2], 4, "t").is_ok());
        let e = validate_ranks(&[], 4, "t").unwrap_err();
        assert!(e.contains("EMPTY"), "{e}");
        let e = validate_ranks(&[3, 4], 4, "t").unwrap_err();
        assert!(e.contains("token id 4 >= head rows 4"), "{e}");
        let e = validate_ranks(&[3, 1, 3], 4, "t").unwrap_err();
        assert!(e.contains("token id 3 appears more than once"), "{e}");
        let e = validate_ranks(&[0, 1, 2, 3, 0], 4, "t").unwrap_err();
        assert!(e.contains("5 ranks for a 4-row head"), "{e}");
    }

    #[test]
    fn gather_rows_is_the_rank_ordered_row_copy() {
        let rows: Vec<u8> = (0..5u8).flat_map(|t| [t, t + 10, t + 20]).collect();
        let g = gather_rows(&rows, 3, &[4, 0, 2]);
        assert_eq!(g, vec![4, 14, 24, 0, 10, 20, 2, 12, 22]);
        assert_ne!(g, gather_rows(&rows, 3, &[0, 4, 2]));
        assert_eq!(gather_rows(&rows, 3, &[0, 1, 2, 3, 4]), rows);
    }

    #[test]
    fn write_and_read_d2t_roundtrip_both_gguf_and_txt() {
        let dir = std::env::temp_dir().join(format!(
            "memra-vocab-d2t-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("ranks.gguf");
        let gguf_str = gguf_path.to_str().unwrap();
        let txt_str = format!("{gguf_str}.txt");

        let ranks = [42i32, 7, 0, 1024, 3];
        write_d2t(gguf_str, &ranks).unwrap();

        let from_gguf = read_d2t(gguf_str).unwrap();
        let from_txt = read_d2t(&txt_str).unwrap();
        assert_eq!(from_gguf, vec![42u32, 7, 0, 1024, 3]);
        assert_eq!(from_txt, from_gguf);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trim_own_head_name_formats_nextn_tensor_name() {
        assert_eq!(
            trim_own_head_name(45),
            "blk.45.nextn.shared_head_head.weight"
        );
        assert_eq!(
            trim_own_head_name(40),
            "blk.40.nextn.shared_head_head.weight"
        );
    }
}
