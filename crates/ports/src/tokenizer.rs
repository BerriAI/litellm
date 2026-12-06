//! Token counting contract (design §12 tokenizer row, D34).

/// Why a text could not be counted, encoded or decoded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TokenizerError {
    #[error("tokenizer failure: {0}")]
    Encode(String),
    /// A token id the encoding does not define (design A.4.1 `/v1/utils/detokenize`).
    #[error("token id {0} is not in the encoding")]
    UnknownToken(u32),
    /// The tokenizer only counts; it does not expose its token ids.
    #[error("the tokenizer does not expose token ids")]
    Unsupported,
}

/// Synchronous token counter. Counting is CPU-bound; callers decide whether to move it onto a
/// blocking thread (design §5.3).
pub trait Tokenizer: Send + Sync {
    /// Number of tokens `text` encodes to; special-token spellings count as ordinary text.
    fn count(&self, text: &str) -> Result<u64, TokenizerError>;

    /// Stable encoding name, e.g. `o200k_base`.
    fn name(&self) -> &'static str;

    /// The token ids `text` encodes to, special-token spellings as ordinary text, so that
    /// `encode(text).len() == count(text)`. A tokenizer that only counts refuses.
    fn encode(&self, _text: &str) -> Result<Vec<u32>, TokenizerError> {
        Err(TokenizerError::Unsupported)
    }

    /// The text `ids` decode to; an id the encoding does not define is refused, never skipped.
    fn decode(&self, _ids: &[u32]) -> Result<String, TokenizerError> {
        Err(TokenizerError::Unsupported)
    }
}
