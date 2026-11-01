#![deny(warnings)]
#![forbid(unsafe_code)]
//! tiktoken-backed `Tokenizer` for the OpenAI `o200k_base` and `cl100k_base` encodings (D34).

mod tiktoken;

pub use litellm_ports::tokenizer::TokenizerError;
pub use tiktoken::{Encoding, TiktokenTokenizer};
