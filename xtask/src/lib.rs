#![deny(warnings)]
#![forbid(unsafe_code)]
//! Workspace automation tasks (subcommands are added by later tasks).

pub mod deps;
pub mod repo;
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
}
