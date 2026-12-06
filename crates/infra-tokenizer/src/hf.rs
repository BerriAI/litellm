use std::path::Path;

use litellm_ports::tokenizer::{Tokenizer, TokenizerError};
use sha2::{Digest, Sha256};

/// A Hugging Face `tokenizer.json` the gateway counts with. The file is not part of the binary:
/// `HfTokenizer::load` reads it from the configured directory and refuses any other content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HfPin {
    pub name: &'static str,
    pub sha256: &'static str,
    pub file: &'static str,
}

/// The pinned tokenizers. A tokenizer is listed only where the encoder's output is checked
/// against ids its publisher documents (`tests/test_suite/fixtures/tokenizer/hf/<name>/SOURCE.md`).
pub const HF_TOKENIZERS: &[HfPin] = &[HfPin {
    name: "gpt2",
    sha256: "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    file: "gpt2/tokenizer.json",
}];

/// Counts tokens with a pinned `tokenizer.json`. Special-token spellings are counted as ordinary
/// text, and no truncation or padding the file declares applies, so the count is the full length.
pub struct HfTokenizer {
    name: &'static str,
    inner: tokenizers::Tokenizer,
}

impl HfTokenizer {
    pub fn load(pin: &HfPin, dir: &Path) -> Result<Self, TokenizerError> {
        let failed = |what: &str, e: &dyn std::fmt::Display| {
            TokenizerError::Encode(format!("{}: {what}: {e}", pin.name))
        };
        let path = dir.join(pin.file);
        let bytes = std::fs::read(&path).map_err(|e| failed("read", &format!("{path:?}: {e}")))?;
        let digest = hex::encode(Sha256::digest(&bytes));
        if digest != pin.sha256 {
            return Err(failed(
                "sha256",
                &format!("{digest} is not the pinned {}", pin.sha256),
            ));
        }
        let mut inner =
            tokenizers::Tokenizer::from_bytes(&bytes).map_err(|e| failed("parse", &e))?;
        inner.set_encode_special_tokens(true);
        inner
            .with_truncation(None)
            .map_err(|e| failed("truncation", &e))?;
        inner.with_padding(None);
        Ok(Self {
            name: pin.name,
            inner,
        })
    }
}

impl Tokenizer for HfTokenizer {
    fn count(&self, text: &str) -> Result<u64, TokenizerError> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|e| TokenizerError::Encode(format!("{}: {e}", self.name)))?;
        u64::try_from(encoding.get_ids().len()).map_err(|e| TokenizerError::Encode(e.to_string()))
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.inner
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|e| TokenizerError::Encode(format!("{}: {e}", self.name)))
    }

    /// `tokenizers` skips an id it does not know; here such an id is refused instead.
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        if let Some(unknown) = ids
            .iter()
            .find(|id| self.inner.id_to_token(**id).is_none())
        {
            return Err(TokenizerError::UnknownToken(*unknown));
        }
        self.inner
            .decode(ids, false)
            .map_err(|e| TokenizerError::Encode(format!("{}: {e}", self.name)))
    }
}
