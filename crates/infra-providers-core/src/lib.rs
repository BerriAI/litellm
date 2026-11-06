#![deny(warnings)]
#![forbid(unsafe_code)]
//! Shared provider adapter infrastructure: transport, error mapping, streaming (design §7.2).

pub mod deadline;
pub mod error;
pub mod retry_after;
pub mod stream;
pub mod transport;
pub mod adapter;
pub mod bound;
pub mod params;
pub mod quirks;
pub mod spec;
pub mod validate;
