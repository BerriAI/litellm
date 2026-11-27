#![deny(warnings)]
#![forbid(unsafe_code)]
//! The outbound A2A client (§8.23.7): card fetch, JSON-RPC calls and SSE streams to registered
//! agents over `litellm-infra-http`.

mod client;
mod sse;

pub use client::{A2aLimits, HttpA2aClient};
