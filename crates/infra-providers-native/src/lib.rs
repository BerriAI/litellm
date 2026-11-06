#![deny(warnings)]
#![forbid(unsafe_code)]
//! Providers with native, non-OpenAI-shaped APIs: ollama and cohere (design §7.3.8).

pub mod cohere;
pub mod ollama;
