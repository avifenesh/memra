//! Thin re-export of `memra_vocab::constrained` with a server metrics registration helper.

pub use memra_vocab::constrained::*;

use memra_tokenizer::Tokenizer;
use std::sync::Arc;

/// Spawn a per-model constraint compiler and register its fail-closed latch in `metrics`.
pub(crate) fn spawn_compiler(
    model: &str,
    tok: Arc<Tokenizer>,
    result_tx: std::sync::mpsc::Sender<ConstraintCompileResult>,
    metrics: &crate::worker::SharedMetrics,
) -> Result<ConstraintCompiler, String> {
    let compiler = ConstraintCompiler::spawn(model, tok, result_tx)?;
    if let Ok(mut metrics) = metrics.lock() {
        metrics
            .constraint_compiler_fail_closed
            .insert(model.to_string(), compiler.fail_closed_flag());
    }
    Ok(compiler)
}
