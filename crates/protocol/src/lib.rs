#![deny(warnings)]
#![forbid(unsafe_code)]
//! Wire-protocol types of the OpenAI, Anthropic and related API families (design §7.1).
//!
//! Every request, response and chunk type names the fields the gateway reads and keeps every other
//! field in [`Extra`], so an unknown field survives a parse and re-serialize unchanged. Fields the
//! gateway only forwards (message content, tool schemas) are held as `Box<RawValue>` and are
//! never re-parsed (§5.3); such types deserialize from text (`serde_json::from_str`/`from_slice`),
//! not from a `serde_json::Value`.

pub mod chat;
pub mod completions;
pub mod embeddings;
mod extra;
pub mod models;
pub mod responses;
pub mod sse;

pub use extra::Extra;
