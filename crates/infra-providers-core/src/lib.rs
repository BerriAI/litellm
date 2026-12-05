#![deny(warnings)]
#![forbid(unsafe_code)]
//! Shared provider adapter infrastructure: transport, error mapping, streaming (design §7.2).

pub mod adapter;
pub mod agent_chat;
pub mod azure_hosts;
pub mod betas;
pub mod bound;
pub mod deadline;
pub mod decisions;
pub mod error;
pub mod events;
pub mod exchange;
pub mod form;
pub mod media;
pub mod native_services;
pub mod params;
pub mod quirks;
pub mod retry_after;
pub mod send;
pub mod services;
pub mod socket;
pub mod spec;
pub mod stream;
pub mod transport;
pub mod validate;
pub mod vector_search;
