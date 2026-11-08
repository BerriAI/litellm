#![deny(warnings)]
#![forbid(unsafe_code)]
//! OpenAI and Azure OpenAI provider adapters (design §7.3.8): the endpoint families beyond chat,
//! on the OpenAI wire.

mod adapter;
mod realtime;
mod status;
mod usage;

pub use adapter::{AZURE, Flavor, OPENAI, OpenAiAdapter, OpenAiDeps};
