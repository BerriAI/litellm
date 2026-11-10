#![deny(warnings)]
#![forbid(unsafe_code)]
//! `Tokenizer`s of the gateway (D34): the OpenAI `o200k_base` and `cl100k_base` encodings built
//! from `tiktoken-rs`, and the Hugging Face tokenizers pinned in `HF_TOKENIZERS`.

mod hf;
mod tiktoken;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

pub use hf::{HF_TOKENIZERS, HfPin, HfTokenizer};
use litellm_ports::tokenizer::Tokenizer;
pub use litellm_ports::tokenizer::TokenizerError;
pub use tiktoken::{Encoding, TiktokenTokenizer};

/// Every tokenizer name a spec's `tokenizer:<name>` may use: the single list that spec validation
/// and the startup loader share.
pub fn builtin_names() -> Vec<&'static str> {
    Encoding::ALL
        .iter()
        .map(|encoding| encoding.name())
        .chain(HF_TOKENIZERS.iter().map(|pin| pin.name))
        .collect()
}

/// The tokenizers of `builtin_names`, by name. A pinned tokenizer that cannot be loaded is left
/// out and reported in `unavailable`; its name stays valid for validation and the callers that
/// look it up find nothing, never another encoding.
pub struct Loaded {
    pub tokenizers: BTreeMap<&'static str, Arc<dyn Tokenizer>>,
    pub unavailable: Vec<(&'static str, TokenizerError)>,
}

/// A tiktoken encoding that fails to build is an error: its rank tables are embedded.
pub fn load_builtin(hf_dir: Option<&Path>) -> Result<Loaded, TokenizerError> {
    let mut tokenizers: BTreeMap<&'static str, Arc<dyn Tokenizer>> = BTreeMap::new();
    for encoding in Encoding::ALL {
        let tokenizer = TiktokenTokenizer::new(encoding)?;
        tokenizers.insert(tokenizer.name(), Arc::new(tokenizer));
    }
    let mut unavailable = Vec::new();
    for pin in HF_TOKENIZERS {
        let loaded = match hf_dir {
            Some(dir) => HfTokenizer::load(pin, dir),
            None => Err(TokenizerError::Encode(format!(
                "{}: no [tokenizers] dir is configured",
                pin.name
            ))),
        };
        match loaded {
            Ok(tokenizer) => {
                tokenizers.insert(pin.name, Arc::new(tokenizer));
            }
            Err(error) => unavailable.push((pin.name, error)),
        }
    }
    Ok(Loaded {
        tokenizers,
        unavailable,
    })
}
