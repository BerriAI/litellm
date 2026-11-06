//! Runs of the official Node SDKs against a gateway (design §11, protocol conformance).
//!
//! The packages are installed from `tests/test_suite/sdk/package-lock.json` only with
//! `npm ci --ignore-scripts`: downloaded code is untrusted data and no install script runs. A
//! case script sends requests to the base URL it is given and prints one JSON line.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Mutex, PoisonError};

use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

use crate::live::{evaluate, mode, skip_log};
use crate::{SupportError, check_case, workspace_root};

const NETWORK_VAR: &str = "LITELLM_TEST_NETWORK";
const STDERR_LIMIT: usize = 2_000;

static INSTALLED: Mutex<bool> = Mutex::new(false);

/// `tests/test_suite/sdk`: the only directory packages are installed into.
pub fn sdk_dir() -> PathBuf {
    workspace_root().join("tests/test_suite/sdk")
}

fn available(program: &str) -> bool {
    Command::new(program)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn missing_dependencies() -> Vec<&'static str> {
    let mut missing = Vec::new();
    if std::env::var(NETWORK_VAR).as_deref() != Ok("1") {
        missing.push(NETWORK_VAR);
    }
    if !available("node") {
        missing.push("node");
    }
    if !available("npm") {
        missing.push("npm");
    }
    missing
}

fn install_is_current() -> bool {
    let modified = |path: PathBuf| {
        std::fs::metadata(path)
            .and_then(|meta| meta.modified())
            .ok()
    };
    let dir = sdk_dir();
    match (
        modified(dir.join("node_modules/.package-lock.json")),
        modified(dir.join("package-lock.json")),
    ) {
        (Some(installed), Some(locked)) => installed >= locked,
        _ => false,
    }
}

fn npm_ci() -> Result<(), SupportError> {
    let output = Command::new("npm")
        .args(["ci", "--ignore-scripts", "--no-audit", "--no-fund"])
        .current_dir(sdk_dir())
        .stdin(Stdio::null())
        .output()?;
    if output.status.success() {
        return Ok(());
    }
    Err(SupportError::Command(format!(
        "npm ci failed ({}): {}",
        output.status,
        truncated(&output.stderr)
    )))
}

fn truncated(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .take(STDERR_LIMIT)
        .collect()
}

/// Installs the locked SDK packages once per process. Returns `false` when `test` is skipped:
/// without `LITELLM_TEST_NETWORK=1`, `node` or `npm`, `Local` mode records the skip in
/// `skipped.tsv` and the other modes fail.
pub fn ensure_installed(test: &str) -> Result<bool, SupportError> {
    if !evaluate(mode()?, test, &missing_dependencies(), skip_log()?)? {
        return Ok(false);
    }
    let mut installed = INSTALLED.lock().unwrap_or_else(PoisonError::into_inner);
    if !*installed {
        if !install_is_current() {
            npm_ci()?;
        }
        *installed = true;
    }
    Ok(true)
}

/// Runs `cases/<case>.mjs` with Node and returns the JSON line it printed last. The gateway key
/// and the arguments travel in the environment, never in the command line.
pub fn run_case(
    case: &str,
    base_url: &Url,
    key: &SecretValue,
    args: &Value,
) -> Result<Value, SupportError> {
    check_case(case)?;
    let script = sdk_dir().join("cases").join(format!("{case}.mjs"));
    let cwd = workspace_root().join("dist/test_suite");
    std::fs::create_dir_all(&cwd)?;
    let output = Command::new("node")
        .arg(&script)
        .current_dir(&cwd)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("LITELLM_SDK_BASE_URL", base_url.as_str())
        .env("LITELLM_SDK_KEY", key.expose())
        .env("LITELLM_SDK_ARGS", args.to_string())
        .stdin(Stdio::null())
        .output()?;
    if !output.status.success() {
        return Err(SupportError::Command(format!(
            "node case `{case}` failed ({}): {}",
            output.status,
            truncated(&output.stderr)
        )));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .ok_or_else(|| SupportError::Command(format!("node case `{case}` printed nothing")))?;
    Ok(serde_json::from_str(line)?)
}
