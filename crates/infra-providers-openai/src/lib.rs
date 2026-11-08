#![deny(warnings)]
#![forbid(unsafe_code)]
//! OpenAI and Azure OpenAI provider adapters (design §7.3.8): the endpoint families beyond chat,
//! on the OpenAI wire.

mod adapter;
mod assistants;
mod audio;
mod batches;
mod bound;
mod containers;
mod evals;
mod files;
mod fine_tuning;
mod images;
mod moderations;
mod realtime;
mod status;
mod usage;
mod vector_stores;
mod video;

pub use adapter::{AZURE, Flavor, OPENAI, OpenAiAdapter, OpenAiDeps};
