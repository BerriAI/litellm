#![deny(warnings)]
#![forbid(unsafe_code)]
//! Structured JSON logging (§8.9): every event and span field is redacted with the shared
//! `SecretRedactor` before it is formatted, so no log line carries a secret value.

mod logging;
pub mod metrics;
mod redact_layer;

pub use logging::{LogConfig, LogHandle, TelemetryError, build_subscriber, init_global};
