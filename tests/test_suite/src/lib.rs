#![deny(warnings)]
#![forbid(unsafe_code)]
//! Shared helpers for the single `test_suite` target.

pub mod async_job_seed;
pub mod bench_dataset;
pub mod billing;
pub mod browser;
pub mod canary;
pub mod catalog_fixture;
pub mod console;
pub mod drill_probe;
pub mod env;
pub mod fake_anthropic;
pub mod fake_azure_blob;
pub mod fake_destination;
pub mod fake_e2b;
pub mod fake_gcs;
pub mod fake_guardrail_vendor;
pub mod fake_ollama;
pub mod fake_opensandbox;
pub mod fake_qdrant;
pub mod fake_s3;
pub mod fake_smtp;
pub mod faults;
pub mod http_fixture;
pub mod keycloak;
pub mod license_keys;
pub mod live;
pub mod mcp_client;
pub mod mcp_fixture;
pub mod oauth_fixture;
pub mod outbox_injector;
pub mod pg;
pub mod process;
pub mod recording_server;
pub mod redis;
pub mod replay;
pub mod runner_harness;
pub mod sdk;
pub mod sdk_replacement;
pub mod semantic_store;
pub mod sequencer_bench;
pub mod server;
pub mod sigv4;
pub mod spans;
pub mod sql_checks;
pub mod stalled_sse_peer;
pub mod stubs;
pub mod tenant;
pub mod ui_plugin_fakes;
pub mod webhook_peer;

use std::path::{Component, Path, PathBuf};

/// Errors raised by test-support helpers.
#[derive(Debug, thiserror::Error)]
pub enum SupportError {
    /// Filesystem failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parse failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// A `dist_dir` case name that is not one plain path component.
    #[error("invalid dist case name `{0}`")]
    InvalidCase(String),
    /// A test fixture could not be derived from its source data.
    #[error("fixture error: {0}")]
    Fixture(String),
    /// A required local service variable is unset.
    #[error("required test service variable `{0}` is not set")]
    MissingService(&'static str),
    /// Live dependencies are missing in `release`/`record` mode.
    #[error("{test}: missing live dependencies: {}", missing.join(","))]
    MissingLiveDependency {
        /// Test identifier.
        test: String,
        /// Names of the missing environment variables.
        missing: Vec<String>,
    },
    /// `LITELLM_TEST_MODE` holds an unknown value.
    #[error("invalid LITELLM_TEST_MODE `{0}` (expected local, release or record)")]
    InvalidTestMode(String),
    /// A URL in the environment failed to parse.
    #[error("invalid url: {0}")]
    Url(#[from] url::ParseError),
    /// xtask database helper failure.
    #[error("xtask error: {0}")]
    Xtask(#[from] xtask::XtaskError),
    /// PostgreSQL failure.
    #[error("sqlx error: {0}")]
    Sqlx(#[from] sqlx::Error),
    /// Redis failure.
    #[error("redis error: {0}")]
    Redis(#[from] ::redis::RedisError),
    /// An external command failed.
    #[error("command failed: {0}")]
    Command(String),
    /// The prebuilt `litellm-server` is older than a source it is built from (plan D29).
    #[error(
        "litellm-server is older than {}; run `cargo build --profile release-fast -p litellm-server`",
        newest_source.display()
    )]
    StaleServerBinary {
        /// The newest source file.
        newest_source: PathBuf,
    },
    /// A wait for a child process condition ran out.
    #[error("timed out: {0}")]
    Timeout(String),
    /// An outbound request of a test helper failed.
    #[error("http error: {0}")]
    Http(#[from] litellm_infra_http::HttpError),
    /// An IdP or browser exchange did not go as the helper requires.
    #[error("idp error: {0}")]
    Idp(String),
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

/// Rejects a case name that is not exactly one normal path component.
pub(crate) fn check_case(case: &str) -> Result<(), SupportError> {
    let mut components = Path::new(case).components();
    let single = matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(name)), None) if name == case
    );
    if single {
        Ok(())
    } else {
        Err(SupportError::InvalidCase(case.to_owned()))
    }
}

/// Deletes and recreates `dist/test_suite/<case>/`, returning its path. `case` must be exactly
/// one normal path component (not empty, `.`, `..`, absolute or containing a separator), so
/// the directory removed is always inside `dist/test_suite/`.
pub fn dist_dir(case: &str) -> Result<PathBuf, SupportError> {
    check_case(case)?;
    let dir = workspace_root().join("dist/test_suite").join(case);
    if dir.exists() {
        make_directories_writable(&dir)?;
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;
    // Owner-only whatever the umask: the CLI refuses a config or data directory wider than 0700.
    std::fs::set_permissions(&dir, std::os::unix::fs::PermissionsExt::from_mode(0o700))?;
    Ok(dir)
}

fn make_directories_writable(dir: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    if !std::fs::symlink_metadata(dir)?.is_dir() {
        return Ok(());
    }
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    for entry in std::fs::read_dir(dir)? {
        make_directories_writable(&entry?.path())?;
    }
    Ok(())
}

/// Path of the vendored model price catalog.
pub fn catalog_path() -> PathBuf {
    workspace_root().join("crates/infra-catalog/data/model_prices_and_context_window.json")
}
