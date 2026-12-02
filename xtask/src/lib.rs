#![deny(warnings)]
#![forbid(unsafe_code)]
//! Workspace automation tasks (subcommands are added by later tasks).

pub mod bench_outbox;
pub mod bench_sequencer;
pub mod bench_upstream;
pub mod catalog_sync;
pub mod console;
pub mod coverage_gate;
pub mod db;
pub mod deps;
pub mod drill;
pub mod gates;
pub mod gen_integrations;
pub mod host_probe;
pub mod k6_quantiles;
pub mod license_keys;
pub mod openapi_client;
pub mod p8_guards;
pub mod parity;
pub mod release;
pub mod release_check;
pub mod replay;
pub mod replay_gate;
pub mod repo;
pub mod span_quantiles;
pub mod strict_scan;
pub mod ttfb_probe;
pub mod zero_python;

/// Errors raised by xtask subcommands.
#[derive(Debug, thiserror::Error)]
pub enum XtaskError {
    /// Filesystem or process-spawn failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// A git invocation exited unsuccessfully.
    #[error("git exited with status {status}: {stderr}")]
    Git {
        /// Exit status (`-1` when terminated by a signal).
        status: i32,
        /// Captured standard error.
        stderr: String,
    },
    /// Output or file content was not valid UTF-8.
    #[error("utf-8 error: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
    /// JSON parse failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// `cargo metadata` failed or lacked the expected data.
    #[error("cargo metadata error: {0}")]
    Metadata(String),
    /// An external command (`createdb`, `dropdb`, `psql`, `cargo sqlx`) exited unsuccessfully.
    #[error("{program} exited with status {status}: {stderr}")]
    Command {
        /// Program name.
        program: &'static str,
        /// Exit status (`-1` when terminated by a signal).
        status: i32,
        /// Captured standard error.
        stderr: String,
    },
    /// A required environment variable is unset.
    #[error("required environment variable `{0}` is not set")]
    MissingEnv(&'static str),
    /// A URL failed to parse.
    #[error("invalid url: {0}")]
    Url(#[from] url::ParseError),
    /// A database name outside the owned `litellm_rust_*` namespace was refused.
    #[error("refusing to touch foreign database `{0}`")]
    ForeignDatabase(String),
    /// A catalog refresh failed (fetch, parse or integrity).
    #[error("catalog sync failed: {0}")]
    Catalog(#[from] catalog_sync::CatalogSyncError),
    /// A benchmark tool received invalid input or its measurement failed.
    #[error("benchmark tool error: {0}")]
    Bench(String),
    /// Invalid replay-import or replay-scan input.
    #[error("replay error: {0}")]
    Replay(String),
    /// An invalid driver manifest.
    #[error("manifest error: {0}")]
    Manifest(String),
    /// A release artifact check failed.
    #[error("release check failed: {0}")]
    Release(String),
    #[error("parity error: {0}")]
    Parity(String),
    /// A container image archive could not be read.
    #[error("image scan: {0}")]
    Image(String),
    /// A drill target, attestation or timeline was refused or malformed.
    #[error("drill error: {0}")]
    Drill(String),
}
