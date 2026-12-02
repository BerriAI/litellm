#![deny(warnings)]
#![forbid(unsafe_code)]
//! Structured JSON logging (§8.9): every event and span field is redacted with the shared
//! `SecretRedactor` before it is formatted, so no log line carries a secret value.

pub mod budget_sources;
pub mod export;
pub mod ledger_sources;
pub mod listener;
mod logging;
pub mod mapping;
mod mcp;
pub mod metrics;
pub mod otlp;
mod platform;
mod redact_layer;
pub mod sentry;
mod service;
mod sources;

pub use logging::{LogConfig, LogHandle, TelemetryError, build_subscriber, init_global};
