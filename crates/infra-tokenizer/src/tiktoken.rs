use
    /// The same empty allowed-special set as `count`, so the ids are the ones counted.
    fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.bpe
            .encode(text, &HashSet::new())
            .map(|(ids, _)| ids)
            .map_err(|e| TokenizerError::Encode(e.to_string()))
    }

    /// `decode_bytes` refuses an id outside the rank table; the bytes must be UTF-8.
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let bytes = self
            .bpe
            .decode_bytes(ids)
            .map_err(|e| TokenizerError::UnknownToken(e.token))?;
        String::from_utf8(bytes).map_err(|e| TokenizerError::Encode(e.to_string()))
    }
 std::collections::HashSet;

use litellm_ports::tokenizer::{Tokenizer, TokenizerError};
use tiktoken_rs::CoreBPE;

/// OpenAI BPE encodings with rank tables embedded in `tiktoken-rs` (no runtime fetch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    O200kBase,
    Cl100kBase,
}

impl Encoding {
    pub(crate) const ALL: [Encoding; 2] = [Self::O200kBase, Self::Cl100kBase];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::O200kBase => "o200k_base",
            Self::Cl100kBase => "cl100k_base",
        }
    }
}

/// Counts tokens with a tiktoken encoding. Special-token spellings such as `<|endoftext|>` are
/// counted as ordinary text, like Python's `encode(text, disallowed_special=())`.
pub struct TiktokenTokenizer {
    encoding: Encoding,
    bpe: CoreBPE,
}

impl TiktokenTokenizer {
    /// Builds the encoding from the embedded rank table. Uses the fallible constructors rather
    /// than tiktoken-rs' singletons, which `unwrap` on initialisation.
    pub fn new(encoding: Encoding) -> Result<Self, TokenizerError> {
        let bpe = match encoding {
            Encoding::O200kBase => tiktoken_rs::o200k_base(),
            Encoding::Cl100kBase => tiktoken_rs::cl100k_base(),
        }
        .map_err(|e| TokenizerError::Encode(format!("load {}: {e}", encoding.name())))?;
        Ok(Self { encoding, bpe })
    }
}

impl Tokenizer for TiktokenTokenizer {
    /// Uses `CoreBPE::count` with an empty allowed-special set: unlike `count_ordinary`, it
    /// reports a regex failure as an error instead of panicking.
    fn count(&self, text: &str) -> Result<u64, TokenizerError> {
        let n = self
            .bpe
            .count(text, &HashSet::new())
            .map_err(|e| TokenizerError::Encode(e.to_string()))?;
        u64::try_from(n).map_err(|e| TokenizerError::Encode(e.to_string()))
    }

    fn name(&self) -> &'static str {
        self.encoding.name()
    }

    /// The same empty allowed-special set as `count`, so the ids are the ones counted.
    fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.bpe
            .encode(text, &HashSet::new())
            .map(|(ids, _)| ids)
            .map_err(|e| TokenizerError::Encode(e.to_string()))
    }

    /// `decode_bytes` refuses an id outside the rank table; the bytes must be UTF-8.
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let bytes = self
            .bpe
            .decode_bytes(ids)
            .map_err(|e| TokenizerError::UnknownToken(e.token))?;
        String::from_utf8(bytes).map_err(|e| TokenizerError::Encode(e.to_string()))
    }
}
