//! Runs of the console's own vitest suites (plan P10 Tasks 34, 36, 44; D13).
//!
//! The packages are installed from `console/package-lock.json` only with `npm ci
//! --ignore-scripts`. A vitest run gets exactly the environment it is handed, plus `PATH`; the
//! seed of principals travels there, never on the command line. Without `LITELLM_TEST_NETWORK=1`,
//! `node` and `npm` a test is skipped in `local` mode and recorded in `skipped.tsv`: a skip is not
//! a pass.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use serde_json::Value;

use crate::live::{evaluate, mode, skip_log};
use crate::{SupportError, workspace_root};

const NETWORK_VAR: &str = "LITELLM_TEST_NETWORK";
const STDERR_LIMIT: usize = 4_000;

static INSTALLED: Mutex<bool> = Mutex::new(false);
static REPORTS: AtomicU64 = AtomicU64::new(0);

/// `console/`: the only directory packages are installed into.
pub fn console_dir() -> PathBuf {
    workspace_root().join("console")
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

/// What a frontend test needs and the machine lacks: the network switch, `node`, `npm`.
pub fn node_available() -> Result<(), Vec<&'static str>> {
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
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}

fn install_is_current() -> bool {
    let modified = |path: PathBuf| {
        std::fs::metadata(path)
            .and_then(|meta| meta.modified())
            .ok()
    };
    let dir = console_dir();
    match (
        modified(dir.join("node_modules/.package-lock.json")),
        modified(dir.join("package-lock.json")),
    ) {
        (Some(installed), Some(locked)) => installed >= locked,
        _ => false,
    }
}

fn truncated(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .take(STDERR_LIMIT)
        .collect()
}

fn npm_ci() -> Result<(), SupportError> {
    let output = Command::new("npm")
        .args(["ci", "--ignore-scripts", "--no-audit", "--no-fund"])
        .current_dir(console_dir())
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

/// Installs the locked packages once per process. Returns `false` when `test` is skipped.
pub fn ensure_installed(test: &str) -> Result<bool, SupportError> {
    let missing = node_available().err().unwrap_or_default();
    if !evaluate(mode()?, test, &missing, skip_log()?)? {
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

/// What one vitest run reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VitestReport {
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    /// Names of the cases that passed.
    pub names: Vec<String>,
    /// Names and messages of the cases that failed.
    pub failures: Vec<String>,
}

/// Runs `vitest run <filter>` in `console/` with `env` as its whole environment (plus `PATH`).
pub fn run_vitest(filter: &str, env: &[(&str, &str)]) -> Result<VitestReport, SupportError> {
    // vitest 5 writes the JSON report to a file, not to stdout: the file lives under `dist/`.
    let out_dir = workspace_root().join("dist/console_vitest");
    std::fs::create_dir_all(&out_dir)?;
    let out_file = out_dir.join(format!(
        "{}-{}.json",
        std::process::id(),
        REPORTS.fetch_add(1, Ordering::Relaxed)
    ));
    let mut command = Command::new(console_dir().join("node_modules/.bin/vitest"));
    command
        .args(["run", "--reporter=json"])
        .arg(format!("--outputFile.json={}", out_file.display()))
        .arg(filter)
        .current_dir(console_dir())
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .stdin(Stdio::null());
    for (name, value) in env {
        command.env(name, value);
    }
    let output = command.output()?;
    let text = std::fs::read_to_string(&out_file).map_err(|error| {
        SupportError::Command(format!(
            "vitest wrote no report ({error}): {}",
            truncated(&output.stderr)
        ))
    })?;
    std::fs::remove_file(&out_file)?;
    let report: Value = serde_json::from_str(&text)?;
    let count = |field: &str| {
        report
            .get(field)
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(0)
    };
    let mut names = Vec::new();
    let mut failures = Vec::new();
    for file in report
        .get("testResults")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        for case in file
            .get("assertionResults")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let title = case
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or_default();
            match case.get("status").and_then(Value::as_str) {
                Some("passed") => names.push(title.to_owned()),
                Some("failed") => {
                    let message = case
                        .get("failureMessages")
                        .and_then(Value::as_array)
                        .and_then(|messages| messages.first())
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    failures.push(format!("{title}: {message}"));
                }
                _ => {}
            }
        }
    }
    Ok(VitestReport {
        passed: count("numPassedTests"),
        failed: count("numFailedTests"),
        skipped: count("numPendingTests") + count("numTodoTests"),
        names,
        failures,
    })
}

const BROWSER_VAR: &str = "LITELLM_TEST_BROWSER";

/// What a browser test needs and the machine lacks: the `LITELLM_TEST_BROWSER=1` switch, the
/// Chromium Playwright installed (`npx playwright install chromium`), `node` and `npm`.
pub fn playwright_available() -> Result<(), Vec<&'static str>> {
    let mut missing = Vec::new();
    if std::env::var(BROWSER_VAR).as_deref() != Ok("1") {
        missing.push(BROWSER_VAR);
    }
    if !chromium_installed() {
        missing.push("playwright_browsers");
    }
    if !available("node") {
        missing.push("node");
    }
    if !available("npm") {
        missing.push("npm");
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}

/// Playwright keeps its browsers in the user's cache; a `chromium-*` folder there is the one
/// `npx playwright install chromium` makes.
fn chromium_installed() -> bool {
    let Some(home) = std::env::var_os("HOME") else {
        return false;
    };
    let cache = PathBuf::from(home).join("Library/Caches/ms-playwright");
    let linux =
        PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/ms-playwright");
    [cache, linux].iter().any(|dir| {
        std::fs::read_dir(dir).is_ok_and(|entries| {
            entries
                .flatten()
                .any(|entry| entry.file_name().to_string_lossy().starts_with("chromium-"))
        })
    })
}

/// Installs the locked packages (once) when the browser prerequisites are present; `false` when
/// `test` is skipped (`local` mode, recorded in `skipped.tsv`).
pub fn ensure_browser_ready(test: &str) -> Result<bool, SupportError> {
    let missing = playwright_available().err().unwrap_or_default();
    if !evaluate(mode()?, test, &missing, skip_log()?)? {
        return Ok(false);
    }
    ensure_installed(test)
}

/// Runs the Playwright specs matching `filter` with `env` as the whole environment (plus `PATH`
/// and `HOME`, which the browser needs); the JSON report's failures are returned by name.
pub fn run_playwright(filter: &str, env: &[(&str, &str)]) -> Result<VitestReport, SupportError> {
    let mut command = Command::new(console_dir().join("node_modules/.bin/playwright"));
    command
        .args([
            "test",
            "--config",
            "e2e/playwright.config.ts",
            "--reporter=json",
            filter,
        ])
        .current_dir(console_dir())
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("HOME", std::env::var_os("HOME").unwrap_or_default())
        .stdin(Stdio::null());
    for (name, value) in env {
        command.env(name, value);
    }
    let output = command.output()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let start = stdout.find('{').ok_or_else(|| {
        SupportError::Command(format!(
            "playwright printed no report: {}",
            truncated(&output.stderr)
        ))
    })?;
    let report: Value = serde_json::from_str(stdout.get(start..).unwrap_or_default())?;
    let mut result = VitestReport {
        passed: 0,
        failed: 0,
        skipped: 0,
        names: Vec::new(),
        failures: Vec::new(),
    };
    collect_specs(&report, &mut result);
    Ok(result)
}

fn collect_specs(node: &Value, out: &mut VitestReport) {
    for suite in node
        .get("suites")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        collect_specs(suite, out);
    }
    for spec in node
        .get("specs")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let title = spec
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let ok = spec.get("ok").and_then(Value::as_bool).unwrap_or(false);
        let skipped = spec
            .get("tests")
            .and_then(Value::as_array)
            .is_some_and(|tests| {
                tests
                    .iter()
                    .all(|t| t.get("status").and_then(Value::as_str) == Some("skipped"))
            });
        if skipped {
            out.skipped += 1;
        } else if ok {
            out.passed += 1;
            out.names.push(title);
        } else {
            out.failed += 1;
            out.failures
                .push(format!("{title}: {}", first_error_lines(spec)));
        }
    }
}

/// The first lines of the first error a failed spec reported (Playwright's `error.message`).
fn first_error_lines(spec: &Value) -> String {
    spec.get("tests")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|test| test.get("results").and_then(Value::as_array))
        .flatten()
        .find_map(|result| {
            result
                .get("error")
                .and_then(|error| error.get("message"))
                .and_then(Value::as_str)
        })
        .map(|message| message.lines().take(12).collect::<Vec<_>>().join("\n"))
        .unwrap_or_else(|| "no error message in the report".to_owned())
}
