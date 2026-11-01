//! Token counting contract (design §12 tokenizer row, D34).

/// Why a text could not be counted.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TokenizerError {
    #[error("tokenizer failure: {0}")]
    Encode(String),
}

/// Synchronous token counter. Counting is CPU-bound; callers decide whether to move it onto a
/// blocking thread (design §5.3).
pub trait Tokenizer: Send + Sync {
    /// Number of tokens `text` encodes to; special-token spellings count as ordinary text.
    fn count(&self, text: &str) -> Result<u64, TokenizerError>;

    /// Stable encoding name, e.g. `o200k_base`.
    fn name(&self) -> &'static str;
}
