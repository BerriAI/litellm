#![deny(warnings)]
#![forbid(unsafe_code)]
//! Wire-protocol types of the OpenAI, Anthropic and related API families (design §7.1).
//!
//! Every request, response and chunk type names the fields the gateway reads and keeps every other
//! field in [`Extra`], so an unknown field survives a parse and re-serialize unchanged. Fields the
//! gateway only forwards (message content, tool schemas, Responses item payloads) are held as
//! `Box<RawValue>` and are never re-parsed (§5.3). A `RawValue` cannot sit in a position serde
//! buffers: inside an untagged or internally tagged enum, or inside a flattened field; the types
//! here keep it in plain struct fields. Types holding one deserialize from text or from a
//! `serde_json::Value` alike.

pub mod a2a;
pub mod agent_platforms;
pub mod assistants;
pub mod audio;
pub mod batches;
pub mod chat;
mod common;
pub mod completions;
pub mod containers;
pub mod decisions;
pub mod embeddings;
pub mod evals;
mod extra;
pub mod files;
pub mod fine_tuning;
pub mod gemini_agents;
pub mod generate_content;
pub mod images;
pub mod interactions;
pub mod messages;
pub mod models;
pub mod moderations;
mod nullable;
pub mod ocr;
pub mod realtime;
pub mod rerank;
pub mod responses;
pub mod search;
pub mod skills;
pub mod sse;
pub mod utils;
pub mod vector_stores;
pub mod video;

pub use common::{CitationsConfig, ContentSource, ListParams, Page};
pub use extra::Extra;
pub use nullable::Nullable;
