//! Read source-coordinate blocks or project an input through one packed GGUF expert bank.
use memra_gguf::{GgmlType, GgufFile, dequant, dsv4_forward::dot};
use serde_json::json;
use std::collections::BTreeMap;
use std::error::Error;
use std::io::{self, BufRead, BufWriter, Write};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let model = GgufFile::open(args.next().ok_or("expected split GGUF path")?)?;
    let mode = args.next();
    if mode.as_deref() == Some("--project") {
        return project(&model);
    }
    if mode.as_deref() == Some("--census") {
        let mut groups = BTreeMap::new();
        let mut banks = BTreeMap::new();
        for t in &model.tensors {
            let name = t
                .name
                .strip_prefix("blk.")
                .and_then(|s| s.split_once('.'))
                .map_or(t.name.as_str(), |(_, name)| name);
            let key = (name.to_owned(), format!("{:?}", t.ggml_type), t.ne.clone());
            let entry = groups.entry(key).or_insert((0usize, 0u64));
            entry.0 += 1;
            entry.1 += t.n_bytes;
            if t.ne.len() == 3 && t.ne[2] == 384 {
                let (offset, end) = model.tensor_file_range(t);
                let file = model
                    .shard_path(t.shard)
                    .file_name()
                    .ok_or("invalid shard path")?;
                let (block, encoded) = t.ggml_type.block_and_type_size();
                banks.insert(&t.name,json!({"shard":file.to_str(),"offset":offset,"range_end":end,
                    "type":format!("{:?}",t.ggml_type),"dimensions":t.ne,"block":block,"encoded":encoded}));
            }
        }
        let rows: Vec<_> = groups.into_iter().map(|((name, ty, dims),(count,bytes))|
            json!({"tensor":name,"type":ty,"dims":dims,"count":count,"bytes":bytes})).collect();
        println!(
            "{}",
            json!({"shards":model.n_shards(),"tensors":model.tensors.len(),"groups":rows,"banks":banks})
        );
        return Ok(());
    }
    let mut stdout = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let (name, expert, input, output): (String, usize, usize, usize) =
            serde_json::from_str(&line?)?;
        let tensor = model.find(&name).ok_or("missing GGUF tensor")?;
        let &[width, height, experts] = tensor.ne.as_slice() else {
            return Err("expected a three-dimensional expert bank".into());
        };
        let (width, height, experts) = (
            usize::try_from(width)?,
            usize::try_from(height)?,
            usize::try_from(experts)?,
        );
        if expert >= experts
            || input.checked_add(128).is_none_or(|end| end > width)
            || output.checked_add(128).is_none_or(|end| end > height)
        {
            return Err("requested block crosses a tensor boundary".into());
        }
        let (elements, encoded) = tensor.ggml_type.block_and_type_size();
        let (elements, encoded) = (elements as usize, encoded as usize);
        if !width.is_multiple_of(elements) {
            return Err("GGUF row is not quant-block aligned".into());
        }
        let row_bytes = width / elements * encoded;
        let first = input / elements;
        let last = (input + 128).div_ceil(elements);
        let inside = input - first * elements;
        let all = model.tensor_data(tensor);
        for row in output..output + 128 {
            let base = (expert * height + row) * row_bytes;
            let packed = &all[base + first * encoded..base + last * encoded];
            let values = dequant::dequantize(tensor.ggml_type, packed, (last - first) * elements);
            for value in &values[inside..inside + 128] {
                stdout.write_all(&value.to_le_bytes())?;
            }
        }
        stdout.flush()?;
    }
    Ok(())
}

/// Each input line supplies a tensor name, expert index and FP32 activation. Emit one
/// little-endian FP32 per output row in stored order, including both halves of fused banks.
fn project(model: &GgufFile) -> Result<(), Box<dyn Error>> {
    let mut stdout = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let (name, expert, input): (String, usize, Vec<f32>) = serde_json::from_str(&line?)?;
        let matrix = model.expert_matrix(&name, expert)?;
        if !matches!(
            matrix.ty,
            GgmlType::IQ2_XXS | GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::IQ4_XS
        ) {
            return Err(format!("unqualified Inkling expert type {:?}", matrix.ty).into());
        }
        if input.len() != matrix.width {
            return Err("invalid activation width".into());
        }
        let mut weights = vec![0.0; matrix.width];
        for row in matrix.data.chunks_exact(matrix.row_bytes) {
            dequant::dequantize_into(matrix.ty, row, &mut weights);
            stdout.write_all(&dot(&weights, &input).to_le_bytes())?;
        }
        stdout.flush()?;
    }
    Ok(())
}
