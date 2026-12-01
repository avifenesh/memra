//! Thin re-export of `memra_vocab::tool_constraint` with a `ModelCaps` adapter.

pub use memra_vocab::tool_constraint::*;

use crate::worker::ModelCaps;

/// Select the constrained tool-call dialect for a loaded model's template capabilities.
pub fn dialect_from_caps(caps: Option<&ModelCaps>) -> Result<ToolDialect, String> {
    ToolDialect::from_template_flags(caps.map(|c| ToolTemplateFlags {
        tools_branch: c.tools_branch,
        dsv4: c.dsv4,
        hy3: c.hy3,
        glm5: c.glm5,
        gemma_think: c.gemma_think,
    }))
}
