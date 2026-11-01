#![deny(warnings)]
#![forbid(unsafe_code)]
//! PostgreSQL adapters: schema verification, identifier and timestamp conversions.

pub mod durability;
pub mod error;
pub mod ids;
pub mod pools;
pub mod revision;
pub mod schema;
