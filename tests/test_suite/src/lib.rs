#![deny(warnings)]
#![forbid(unsafe_code)]
//! Shared helpers for the single `test_suite` target.

use std::path::{Path, PathBuf};

/// Errors raised by test-support helpers.
#[derive(Debug, thiserror::Error)]
pub enum SupportError {
    /// Filesystem failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parse failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Workspace root (`CARGO_MANIFEST_DIR/../..`).
pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Path of a fixture under `tests/test_suite/fixtures/`.
pub fn fixture_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join(rel)
}

/// Reads and parses a JSON file.
pub fn read_json(path: &Path) -> Result<serde_json::Value, SupportError> {
    let text = std::fs::read_to_string(path)?;
    Ok(serde_json::from_str(&text)?)
}

/// Deletes and recreates `dist/test_suite/<case>/`, returning its path.
pub fn dist_dir(case: &str) -> Result<PathBuf, SupportError> {
    let dir = workspace_root().join("dist/test_suite").join(case);
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Path of the vendored model price catalog.
pub fn catalog_path() -> PathBuf {
    workspace_root().join("crates/infra-catalog/data/model_prices_and_context_window.json")
}
