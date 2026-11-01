#![deny(warnings)]
#![forbid(unsafe_code)]
//! Redis access (§4.1): lazy connect with background reconnect, hash-tagged key space and
//! cluster-safe Lua script execution.

pub mod client;
pub mod config;
pub mod error;
pub mod keys;
pub mod script;

pub use client::{RedisClient, RedisStatus};
pub use config::{RedisConfig, RedisMode};
pub use error::RedisError;
pub use keys::KeySpace;
pub use script::Script;
