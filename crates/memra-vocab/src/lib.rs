//! Vocabulary trimming (`d2t` rank maps for FR-Spec), speculative token-constraint contracts,
//! and `llguidance`-backed grammar and tool-call token masking for the `memra` inference engine.
//!
//! Pure CPU crate with zero CUDA dependencies. Callers that only need FR-Spec vocabulary maps
//! and the [`SpecConstraint`] trait (such as `memra-engine`) can disable default features to
//! avoid pulling in `llguidance` or `memra-tokenizer`.

pub mod d2t;

#[cfg(feature = "constrained")]
pub mod constrained;
#[cfg(feature = "constrained")]
pub mod tool_constraint;

/// Hook for request-scoped token constraints (JSON mode, JSON schema, constrained tool calls)
/// during speculative decoding.
///
/// The engine calls `mask_logits` before host-side sampling, `is_allowed` to validate verified
/// draft tokens, and `consume` to advance committed state with each emitted token. Optional
/// `draft_*` methods let the engine project grammar masks onto speculative draft proposals
/// without mutating committed matcher state.
pub trait SpecConstraint {
    /// Apply `-inf` to disallowed token ids on a host logits row.
    fn mask_logits(&mut self, logits: &mut [f32]) -> Result<(), String>;
    /// Whether `tok` is legal in the current committed constraint state.
    fn is_allowed(&mut self, tok: u32) -> Result<bool, String>;
    /// Advance the committed constraint state with an emitted token.
    fn consume(&mut self, tok: u32) -> Result<(), String>;

    /// Whether draft-side speculative masking is enabled on this hook.
    fn draft_mask_enabled(&self) -> bool {
        false
    }

    /// Start a speculative draft chain by cloning the current committed constraint state.
    fn draft_begin(&mut self) -> Result<(), String> {
        Ok(())
    }

    /// Packed 32-bit bitset words of allowed target-vocab ids for the next speculative draft step.
    /// `None` leaves draft sampling unmasked.
    fn draft_mask_words(&mut self) -> Result<Option<Vec<u32>>, String> {
        Ok(None)
    }

    /// Advance the speculative draft state with a proposed token. Returning `false` stops
    /// extending the current draft chain while keeping previously drafted tokens for verify.
    fn draft_advance(&mut self, _tok: u32) -> Result<bool, String> {
        Ok(false)
    }
}
