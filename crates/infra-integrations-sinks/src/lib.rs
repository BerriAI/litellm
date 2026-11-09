#![deny(warnings)]
#![forbid(unsafe_code)]
//! Integration drivers that post events to a destination the tenant names (design §8.19.2 B,
//! §8.19.9). Every send goes through the egress the framework hands in.

mod aws;
pub mod azure_storage;
pub mod clickhouse;
mod cloud;
pub mod config;
pub mod datadog;
pub mod datadog_metrics;
pub mod dynamodb;
pub mod gcs;
pub mod generic_api;
pub mod pointfive;
pub mod presets;
pub mod pubsub;
mod rows;
pub mod s3;
pub mod sentinel;
pub mod sqs;
pub mod supabase;
mod tokens;
pub mod zerobus;

pub use tokens::SdkTokens;
