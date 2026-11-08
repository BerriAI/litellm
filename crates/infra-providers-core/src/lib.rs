#![deny(warnings)]
#![forbid(unsafe_code)]
//! Shared provider adapter infrastructure: transport, error mapping, streaming (design §7.2).

pub mod deadline;
pub mod error;
pub mod events;
pub mod exchange;
pub mod form;
pub mod retry_after;
pub mod socket;
pub mod stream;
pub mod transport;
