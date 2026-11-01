#![deny(warnings)]
#![forbid(unsafe_code)]
//! PostgreSQL adapters: schema verification, identifier and timestamp conversions.

pub mod catalog;
pub mod credentials;
pub mod durability;
pub mod error;
pub mod ids;
pub mod jobs;
pub mod listener;
pub mod pools;
pub mod revision;
pub mod schema;
pub mod snapshot;
