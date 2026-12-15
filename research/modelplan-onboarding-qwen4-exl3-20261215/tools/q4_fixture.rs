//! Export only the reference fixture's inputs to the independent CPU oracle.
use memra_gguf::model_packs;
use memra_reference::{deterministic_fixture, execute_tokens};
use std::io::{BufWriter, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pack = model_packs::by_alias("qwen4_moe").unwrap();
    let plan = pack.compile_tiny_plan()?;
    let f = deterministic_fixture(&plan)?;
    let mut file = BufWriter::new(std::fs::File::create("fixture.tsv")?);
    writeln!(file, "tokens\t{:?}", f.token_ids)?;
    for (id, t) in &f.weights {
        write!(file, "{id:?}\t{:?}\t", t.shape)?;
        if let Some(ints) = &t.ints {
            writeln!(file, "{ints:?}")?;
        } else {
            writeln!(file, "{:?}", t.data)?;
        }
    }
    file.flush()?;
    let out = execute_tokens(&plan, &f.weights, &f.token_ids, f.decode_from)?;
    let mut ref_file = BufWriter::new(std::fs::File::create("reference.tsv")?);
    for (i, layer) in out.layer_hidden.iter().enumerate() {
        writeln!(ref_file, "layer{i}\t{layer:?}")?;
    }
    writeln!(ref_file, "main\t{:?}", out.logits)?;
    for draft in &out.mtp {
        writeln!(ref_file, "hidden\t{:?}", draft.hidden)?;
        writeln!(ref_file, "mtp:{}\t{:?}", draft.depth, draft.logits)?;
    }
    Ok(())
}
