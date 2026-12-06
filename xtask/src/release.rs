use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use jiff::Timestamp;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::XtaskError;
use crate::gates::verdict::Verdict;
use crate::parity::cli::{
    Args as ParityArgs, build_run_artifact, load_run_artifact, run_with_current as run_parity,
};
use crate::parity::gate::{ParityFinding, ParityRule, Profile, RunArtifact, passed_in};
use crate::parity::ledger::{Waiver, load_approvers, load_waivers};
use crate::parity::results::{Run, SkipRow, TestOutcome, load as load_run};
use crate::release_check::{ClientMajor, api_path_major, check_client_major};
use crate::repo::{git_text, source_tip, tip_valid};
use crate::strict_scan::scan as strict_scan;

pub const SKIPPED_FILE: &str = "skipped.tsv";
pub const OPPORTUNISTIC_REASON: &str = "missing: no opportunistic sample (adr_010 §2)";
pub const TEST_MODE_VARIABLE: &str = "LITELLM_TEST_MODE";
const ROOT_MANIFEST: &str = "Cargo.toml";
const CLEANUP_ATTESTATION_PATH: &str = "docs/release/cleanup-attestation.toml";
const DESIGN_PATH: &str = "docs/superpowers/specs/2026-10-31-rust-rewrite-design.md";
const LEDGER_PATH: &str = "docs/parity/ledger.toml";
const WAIVERS_PATH: &str = "docs/parity/waivers.toml";
const APPROVERS_PATH: &str = "docs/parity/approvers.toml";
const LIVE_DEBTS_PATH: &str = "docs/parity/live_debts.toml";
const REQUIRED_DRILLS_PATH: &str = "docs/parity/required_drills.toml";
const DRILL_RECORDS_DIR: &str = "docs/release/drills";
const BENCH_RESULTS_DIR: &str = "docs/bench/results";
const CATALOG_PATH: &str = "crates/infra-catalog/data/model_prices_and_context_window.json";
const SDK_LOCK_PATH: &str = "tests/test_suite/sdk/package-lock.json";
const CONFIG_DIR: &str = "config";
const STALE_SKIPPED_PATH: &str = "dist/test_suite/skipped.tsv";
const REFUSED_TEST_ARGS: [&str; 4] = ["--skip", "--exact", "--ignored", "--include-ignored"];
const PYTHON_NAMES: [&str; 4] = ["python", "python3", "pip", "pip3"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Preconditions,
    Static,
    Build,
    StrictRun,
    Coverage,
    Parity,
    StrictScan,
    ReplayGate,
    BenchVerdicts,
    DrillRecords,
    LiveDebts,
    ImageScan,
    Report,
}

impl Stage {
    pub fn name(self) -> &'static str {
        match self {
            Stage::Preconditions => "preconditions",
            Stage::Static => "static",
            Stage::Build => "build",
            Stage::StrictRun => "strict_run",
            Stage::Coverage => "coverage",
            Stage::Parity => "parity",
            Stage::StrictScan => "strict_scan",
            Stage::ReplayGate => "replay_gate",
            Stage::BenchVerdicts => "bench_verdicts",
            Stage::DrillRecords => "drill_records",
            Stage::LiveDebts => "live_debts",
            Stage::ImageScan => "image_scan",
            Stage::Report => "report",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageResult {
    pub stage: Stage,
    pub ok: bool,
    pub detail: String,
}

pub fn plan(_profile: Profile) -> Vec<Stage> {
    vec![
        Stage::Preconditions,
        Stage::Static,
        Stage::Build,
        Stage::StrictRun,
        Stage::Coverage,
        Stage::Parity,
        Stage::StrictScan,
        Stage::ReplayGate,
        Stage::BenchVerdicts,
        Stage::DrillRecords,
        Stage::LiveDebts,
        Stage::ImageScan,
        Stage::Report,
    ]
}

pub fn check_test_args(args: &[String]) -> Result<(), XtaskError> {
    for arg in args {
        let flag = arg.split('=').next().unwrap_or(arg);
        if REFUSED_TEST_ARGS.contains(&flag) {
            return Err(XtaskError::Parity(format!(
                "libtest argument `{arg}` would narrow the strict run"
            )));
        }
        if !arg.starts_with('-') {
            return Err(XtaskError::Parity(format!(
                "`{arg}` looks like a test filter or a detached flag value, use `--flag=value`"
            )));
        }
    }
    Ok(())
}

pub fn check_skipped(run: &Run, allowed_reason: &str) -> Vec<ParityFinding> {
    run.skipped
        .iter()
        .filter(|skip| skip.reason != allowed_reason)
        .map(|skip| ParityFinding {
            rule: ParityRule::R3TestNotPassed,
            row: None,
            detail: format!(
                "test `{}` was skipped with reason `{}`, only `{allowed_reason}` is allowed",
                skip.test, skip.reason
            ),
            blocking: true,
        })
        .collect()
}

fn is_python_name(name: &str) -> bool {
    PYTHON_NAMES.contains(&name)
        || name
            .strip_prefix("python3.")
            .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
}

pub fn path_has_python(path: &OsStr) -> Option<PathBuf> {
    std::env::split_paths(path)
        .filter(|dir| !dir.as_os_str().is_empty())
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flatten()
        .filter_map(Result::ok)
        .find(|entry| {
            entry.file_name().to_str().is_some_and(is_python_name) && entry.path().is_file()
        })
        .map(|entry| entry.path())
}

pub fn interpreter_violation(profile: Profile, path: &OsStr) -> Option<PathBuf> {
    (profile == Profile::Cutover)
        .then(|| path_has_python(path))
        .flatten()
}

pub const CARGO_STATIC: [&[&str]; 2] = [
    &["fmt", "--all", "--", "--check"],
    &[
        "clippy",
        "--release",
        "--workspace",
        "--all-targets",
        "--",
        "-D",
        "warnings",
    ],
];

pub const XTASK_STATIC: [&[&str]; 7] = [
    &["sqlx-prepare", "--check"],
    &["zero-python"],
    &["deps"],
    &["replay-scan"],
    &["openapi-client", "--check"],
    &["release-check"],
    &["strict-scan"],
];

pub fn remove_stale_skipped(root: &Path) -> Result<bool, XtaskError> {
    let path = root.join(STALE_SKIPPED_PATH);
    match std::fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err.into()),
    }
}

pub fn child_command(program: &str, args: &[&str], root: &Path) -> Command {
    let mut command = Command::new(program);
    command
        .args(args)
        .current_dir(root)
        .env(TEST_MODE_VARIABLE, "release");
    command
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Totals {
    pub passed: usize,
    pub failed: usize,
    pub ignored: usize,
    pub skipped: usize,
}

pub fn totals(run: &Run) -> Totals {
    let count = |wanted| run.outcomes.values().filter(|o| **o == wanted).count();
    Totals {
        passed: count(TestOutcome::Ok),
        failed: count(TestOutcome::Failed),
        ignored: count(TestOutcome::Ignored),
        skipped: run.skipped.len(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub source_tip: String,
    pub head: String,
    pub profile: Profile,
    pub started_at: String,
    pub image_digests: Vec<String>,
    pub config_sha256: Vec<(String, String)>,
    pub sdk_locks: Vec<(String, String)>,
    pub catalog_sha256: String,
    pub stages: Vec<StageResult>,
    pub totals: Totals,
    pub skipped: Vec<SkipRow>,
    pub waivers: Vec<String>,
    pub n_min: Option<u64>,
    pub replay_samples: Option<u64>,
    pub open_rows: Vec<String>,
    pub cutover: Option<Cutover>,
}

/// The nine cutover conditions of the go-live checklist, computed from one `release-gate` run. The
/// Python cleanup attestation is not one of them: it is a post-cutover fact, checked by
/// `post_cutover_check` after T-0 (design section 13, ruling 90).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cutover {
    pub gates_green: bool,
    pub no_open_rows: bool,
    pub artifacts_valid: bool,
    pub replay_fresh: bool,
    pub bench_conforming: bool,
    pub drills_recorded: bool,
    pub live_debts_cleared: bool,
    pub python_free_path: bool,
    pub version_ga: bool,
}

const GATE_STAGES: [Stage; 5] = [
    Stage::Static,
    Stage::Build,
    Stage::StrictRun,
    Stage::Coverage,
    Stage::StrictScan,
];

fn stage_ok(stages: &[StageResult], stage: Stage) -> bool {
    stages.iter().any(|s| s.stage == stage && s.ok)
}

/// A stage that did not run counts as not ok.
pub fn cutover(stages: &[StageResult], open_rows: &[String], version_ga: bool) -> Cutover {
    Cutover {
        gates_green: GATE_STAGES.iter().all(|stage| stage_ok(stages, *stage)),
        no_open_rows: open_rows.is_empty() && stage_ok(stages, Stage::Parity),
        artifacts_valid: stage_ok(stages, Stage::Parity),
        replay_fresh: stage_ok(stages, Stage::ReplayGate),
        bench_conforming: stage_ok(stages, Stage::BenchVerdicts),
        drills_recorded: stage_ok(stages, Stage::DrillRecords),
        live_debts_cleared: stage_ok(stages, Stage::LiveDebts),
        python_free_path: stage_ok(stages, Stage::Preconditions)
            && stage_ok(stages, Stage::ImageScan),
        version_ga,
    }
}

impl Cutover {
    pub fn items(&self) -> [(&'static str, bool); 9] {
        [
            ("gates_green", self.gates_green),
            ("no_open_rows", self.no_open_rows),
            ("artifacts_valid", self.artifacts_valid),
            ("replay_fresh", self.replay_fresh),
            ("bench_conforming", self.bench_conforming),
            ("drills_recorded", self.drills_recorded),
            ("live_debts_cleared", self.live_debts_cleared),
            ("python_free_path", self.python_free_path),
            ("version_ga", self.version_ga),
        ]
    }

    pub fn failing(&self) -> Vec<&'static str> {
        self.items()
            .into_iter()
            .filter(|(_, ok)| !ok)
            .map(|(name, _)| name)
            .collect()
    }

    pub fn all_green(&self) -> bool {
        self.failing().is_empty()
    }
}

/// `[workspace.package] version` of the root manifest, which `litellm-client` takes as its own.
fn workspace_version(cargo_toml: &str) -> Result<String, XtaskError> {
    let manifest: toml::Value = toml::from_str(cargo_toml)
        .map_err(|err| XtaskError::Parity(format!("root manifest: {err}")))?;
    manifest
        .get("workspace")
        .and_then(|w| w.get("package"))
        .and_then(|p| p.get("version"))
        .and_then(toml::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            XtaskError::Parity("root manifest has no workspace.package.version".to_owned())
        })
}

/// Ruling 138 (plan P12 Task 39b, P11 OD-12): a cutover needs a GA client whose major equals the
/// `/admin/v<N>` major of the exported admin API. A `0.y.z` client, which `release-check` lets
/// pass with a note, is refused here, and so is a client at another major.
fn client_follows_admin_api(root: &Path) -> Result<(), XtaskError> {
    let version = workspace_version(&std::fs::read_to_string(root.join("Cargo.toml"))?)?;
    let api = api_path_major(&std::fs::read_to_string(
        root.join(crate::openapi_client::DEFAULT_SPEC),
    )?)?;
    match check_client_major(&version, api)? {
        ClientMajor::Agrees => Ok(()),
        ClientMajor::PreRelease => Err(XtaskError::Parity(format!(
            "litellm-client {version} is a 0.y.z pre-release; the cutover needs 1.0.0 or later at API v{api}"
        ))),
    }
}

/// Whether `[workspace.package] version` of the root manifest is at least 1.0.0 (client, CLI and
/// server are versioned together at GA).
pub fn workspace_version_is_ga(cargo_toml: &str) -> Result<bool, XtaskError> {
    let version = workspace_version(cargo_toml)?;
    let major = version
        .split('.')
        .next()
        .and_then(|major| major.parse::<u64>().ok())
        .ok_or_else(|| XtaskError::Parity(format!("workspace version `{version}` has no major")))?;
    Ok(major >= 1)
}

/// One environment's post-cutover check that no Python LiteLLM remains.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CleanupEnvironment {
    pub name: String,
    pub checked_by: String,
    pub checked_at: String,
    pub python_instances: u64,
    pub python_images: u64,
    pub python_deploy_configs: u64,
    pub python_ops_scripts: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCleanup {
    #[serde(default)]
    expected: Vec<String>,
    #[serde(default)]
    environment: Vec<CleanupEnvironment>,
}

/// Checks the cleanup attestation: at least one entry, one entry for every name in `expected`,
/// no duplicate or blank field, a parsable date, and zero Python leftovers everywhere.
pub fn check_cleanup_attestation(text: &str) -> Result<(), XtaskError> {
    let raw: RawCleanup = toml::from_str(text)
        .map_err(|err| XtaskError::Parity(format!("cleanup attestation: {err}")))?;
    let fail = |detail: String| Err(XtaskError::Parity(format!("cleanup attestation: {detail}")));
    if raw.environment.is_empty() {
        return fail("no environment has been attested".to_owned());
    }
    let mut seen = std::collections::BTreeSet::new();
    for entry in &raw.environment {
        if !seen.insert(entry.name.as_str()) {
            return fail(format!("environment `{}` is listed twice", entry.name));
        }
        if [&entry.name, &entry.checked_by, &entry.checked_at]
            .iter()
            .any(|field| field.trim().is_empty())
        {
            return fail(format!("environment `{}` has a blank field", entry.name));
        }
        if entry.checked_at.parse::<jiff::civil::Date>().is_err()
            && entry.checked_at.parse::<Timestamp>().is_err()
        {
            return fail(format!(
                "environment `{}` has the unreadable date `{}`",
                entry.name, entry.checked_at
            ));
        }
        let leftovers = [
            entry.python_instances,
            entry.python_images,
            entry.python_deploy_configs,
            entry.python_ops_scripts,
        ];
        if leftovers.iter().any(|count| *count != 0) {
            return fail(format!(
                "environment `{}` still has Python LiteLLM",
                entry.name
            ));
        }
    }
    match raw
        .expected
        .iter()
        .find(|name| !seen.contains(name.as_str()))
    {
        Some(missing) => fail(format!("environment `{missing}` has no entry")),
        None => Ok(()),
    }
}

fn cutover_inputs(ctx: &Context) -> (bool, Vec<String>) {
    let mut problems = Vec::new();
    let version_ga = std::fs::read_to_string(ctx.root.join(ROOT_MANIFEST))
        .map_err(XtaskError::from)
        .and_then(|text| workspace_version_is_ga(&text))
        .unwrap_or_else(|err| {
            problems.push(err.to_string());
            false
        });
    (version_ga, problems)
}

/// The post-cutover check, run after T-0 (design section 13 "cleanup", ruling 90): the cleanup
/// attestation under `root` must be complete before the launch is closed. It is not a cutover
/// condition, because the attestation can only be written once the Python instances are gone.
pub fn post_cutover_check(root: &Path) -> Result<(), XtaskError> {
    check_cleanup_attestation(&std::fs::read_to_string(
        root.join(CLEANUP_ATTESTATION_PATH),
    )?)
}

fn profile_name(profile: Profile) -> &'static str {
    match profile {
        Profile::Rc => "rc",
        Profile::Cutover => "cutover",
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub fn sdk_lock_versions(lock: &str) -> Result<Vec<(String, String)>, XtaskError> {
    let value: serde_json::Value = serde_json::from_str(lock)?;
    let packages = value
        .get("packages")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| {
            XtaskError::Parity("package-lock.json has no `packages` object".to_owned())
        })?;
    packages
        .iter()
        .filter_map(|(key, package)| {
            let name = key.strip_prefix("node_modules/")?;
            (!name.contains("node_modules/")).then_some((name, package))
        })
        .map(|(name, package)| {
            let version = package
                .get("version")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| XtaskError::Parity(format!("lock entry `{name}` has no version")))?;
            Ok((name.to_owned(), version.to_owned()))
        })
        .collect()
}

fn file_digests(dir: &Path) -> Result<Vec<(String, String)>, XtaskError> {
    let mut out = Vec::new();
    if !dir.is_dir() {
        return Ok(out);
    }
    let mut entries: Vec<_> = std::fs::read_dir(dir)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries.into_iter().filter(|e| e.path().is_file()) {
        out.push((
            entry.file_name().to_string_lossy().into_owned(),
            sha256_hex(&std::fs::read(entry.path())?),
        ));
    }
    Ok(out)
}

fn report_json(report: &Report) -> serde_json::Value {
    serde_json::json!({
        "source_tip": report.source_tip,
        "head": report.head,
        "head_at_report": report.head,
        "profile": profile_name(report.profile),
        "started_at": report.started_at,
        "image_digests": report.image_digests,
        "config_sha256": report.config_sha256,
        "sdk_locks": report.sdk_locks,
        "catalog_sha256": report.catalog_sha256,
        "stages": report.stages.iter().map(|s| serde_json::json!({
            "stage": s.stage.name(), "ok": s.ok, "detail": s.detail,
        })).collect::<Vec<_>>(),
        "totals": {
            "passed": report.totals.passed,
            "failed": report.totals.failed,
            "ignored": report.totals.ignored,
            "skipped": report.totals.skipped,
        },
        "skipped": report.skipped.iter().map(|s| serde_json::json!({
            "test": s.test, "reason": s.reason,
        })).collect::<Vec<_>>(),
        "waivers": report.waivers,
        "n_min": report.n_min,
        "replay_samples": report.replay_samples,
        "open_rows": report.open_rows,
        "cutover": report.cutover.map(|c| c.items().into_iter().map(|(name, ok)| (name.to_owned(), serde_json::Value::from(ok))).collect::<serde_json::Map<_, _>>()),
    })
}

fn pairs_markdown(title: &str, pairs: &[(String, String)]) -> String {
    let rows: String = pairs
        .iter()
        .map(|(name, value)| format!("- {name}: {value}\n"))
        .collect();
    format!("## {title}\n\n{rows}\n")
}

fn report_markdown(report: &Report) -> String {
    let stages: String = report
        .stages
        .iter()
        .map(|s| {
            format!(
                "- {}: {} {}\n",
                s.stage.name(),
                if s.ok { "ok" } else { "FAILED" },
                s.detail
            )
        })
        .collect();
    let waivers: String = report.waivers.iter().map(|w| format!("- {w}\n")).collect();
    let cutover: String = report.cutover.map_or_else(String::new, |state| {
        let rows: String = state
            .items()
            .into_iter()
            .map(|(name, ok)| format!("- {name}: {}\n", if ok { "ok" } else { "FAILED" }))
            .collect();
        format!("## Cutover\n\n{rows}\n")
    });
    format!(
        "# Release report ({})\n\nsource tip: {}\nhead: {}\nstarted at: {}\ncatalog sha256: {}\nimage digests: {}\n\ntests: {} passed, {} failed, {} ignored, {} skipped\nopen rows: {}\n\n## Stages\n\n{stages}\n{}{}{cutover}## Waivers\n\n{waivers}",
        profile_name(report.profile),
        report.source_tip,
        report.head,
        report.started_at,
        report.catalog_sha256,
        report.image_digests.join(", "),
        report.totals.passed,
        report.totals.failed,
        report.totals.ignored,
        report.totals.skipped,
        report.open_rows.len(),
        pairs_markdown("Configuration sha256", &report.config_sha256),
        pairs_markdown("SDK lock versions", &report.sdk_locks),
    )
}

pub fn write_report(report: &Report, dir: &Path) -> Result<(), XtaskError> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        dir.join("report.json"),
        serde_json::to_vec_pretty(&report_json(report))?,
    )?;
    std::fs::write(dir.join("report.md"), report_markdown(report))?;
    Ok(())
}

#[derive(Debug, Clone)]
pub struct Context {
    pub root: PathBuf,
    pub profile: Profile,
    pub out: PathBuf,
    pub runs: Vec<PathBuf>,
    pub rc_report: Option<PathBuf>,
    pub images: Vec<PathBuf>,
}

fn result(stage: Stage, ok: bool, detail: impl Into<String>) -> StageResult {
    StageResult {
        stage,
        ok,
        detail: detail.into(),
    }
}

fn run_checked(stage: Stage, mut command: Command) -> StageResult {
    match command
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
    {
        Ok(out) if out.status.success() => result(stage, true, ""),
        Ok(out) => result(
            stage,
            false,
            format!(
                "{:?} exited with {}: {}",
                command.get_program(),
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        ),
        Err(err) => result(stage, false, format!("{:?}: {err}", command.get_program())),
    }
}

pub fn preconditions(ctx: &Context) -> StageResult {
    let outcome = (|| -> Result<(), XtaskError> {
        let dirty = !git_text(&ctx.root, &["status", "--porcelain"])?
            .trim()
            .is_empty();
        if dirty && ctx.profile == Profile::Cutover {
            return Err(XtaskError::Parity("the working tree is dirty".to_owned()));
        }
        // Before the host tool checks, so a pre-release or mismatched client is named on any host.
        if ctx.profile == Profile::Cutover {
            client_follows_admin_api(&ctx.root)?;
        }
        remove_stale_skipped(&ctx.root)?;
        for (program, args) in [
            ("cargo", ["llvm-cov", "--version"]),
            ("rustup", ["component", "list"]),
        ] {
            let out = Command::new(program).args(args).output()?;
            let text = String::from_utf8_lossy(&out.stdout);
            let missing = !out.status.success()
                || (program == "rustup"
                    && !text
                        .lines()
                        .any(|l| l.starts_with("llvm-tools") && l.contains("(installed)")));
            if missing {
                return Err(XtaskError::Parity(format!(
                    "`{program} {}` check failed",
                    args.join(" ")
                )));
            }
        }
        if let Some(found) =
            std::env::var_os("PATH").and_then(|path| interpreter_violation(ctx.profile, &path))
        {
            return Err(XtaskError::Parity(format!(
                "interpreter on PATH: {}",
                found.display()
            )));
        }
        Ok(())
    })();
    match outcome {
        Ok(()) => result(Stage::Preconditions, true, ""),
        Err(err) => result(Stage::Preconditions, false, err.to_string()),
    }
}

fn xtask_exe() -> Result<PathBuf, XtaskError> {
    Ok(std::env::current_exe()?)
}

pub fn static_stage(ctx: &Context) -> StageResult {
    let exe = match xtask_exe() {
        Ok(exe) => exe,
        Err(err) => return result(Stage::Static, false, err.to_string()),
    };
    let exe = exe.to_string_lossy().into_owned();
    let failures: Vec<String> = CARGO_STATIC
        .iter()
        .map(|args| (child_command("cargo", args, &ctx.root), args.join(" ")))
        .chain(
            XTASK_STATIC
                .iter()
                .map(|args| (child_command(&exe, args, &ctx.root), args.join(" "))),
        )
        .map(|(command, label)| (run_checked(Stage::Static, command), label))
        .filter(|(outcome, _)| !outcome.ok)
        .map(|(outcome, label)| format!("{label}: {}", outcome.detail))
        .collect();
    result(Stage::Static, failures.is_empty(), failures.join("; "))
}

pub fn build_stage(ctx: &Context) -> StageResult {
    run_checked(
        Stage::Build,
        child_command(
            "cargo",
            &["build", "--release", "--all-features"],
            &ctx.root,
        ),
    )
}

fn capture(mut command: Command, target: &Path) -> Result<bool, XtaskError> {
    let out = command.stderr(Stdio::inherit()).output()?;
    std::fs::write(target, &out.stdout)?;
    Ok(out.status.success())
}

/// The environment `cargo llvm-cov show-env` prints: under it a plain `cargo build` or `cargo test`
/// compiles the workspace crates instrumented into the ordinary target directory, and
/// `cargo llvm-cov report` reads the profiles those executables write.
pub type CoverageEnv = Vec<(String, String)>;

pub fn coverage_env(root: &Path) -> Result<CoverageEnv, XtaskError> {
    let out = Command::new("cargo")
        .args(["llvm-cov", "show-env"])
        .current_dir(root)
        .stderr(Stdio::inherit())
        .output()?;
    if !out.status.success() {
        return Err(XtaskError::Release(format!(
            "`cargo llvm-cov show-env` exited with {}",
            out.status
        )));
    }
    parse_show_env(&String::from_utf8(out.stdout)?)
}

/// Parses the `KEY=VALUE` lines of `cargo llvm-cov show-env`, whose values are POSIX shell words:
/// bare, `'...'` quoted, or `\`-escaped characters, possibly concatenated.
pub fn parse_show_env(text: &str) -> Result<CoverageEnv, XtaskError> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let malformed = || XtaskError::Release(format!("unreadable show-env line `{line}`"));
            let (key, raw) = line.split_once('=').ok_or_else(malformed)?;
            if key.is_empty() || key.contains(char::is_whitespace) {
                return Err(malformed());
            }
            Ok((key.to_owned(), shell_unquote(raw).ok_or_else(malformed)?))
        })
        .collect()
}

fn shell_unquote(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        match c {
            '\'' => loop {
                match chars.next()? {
                    '\'' => break,
                    inner => out.push(inner),
                }
            },
            '\\' => out.push(chars.next()?),
            other => out.push(other),
        }
    }
    Some(out)
}

/// `profile.release` strips symbols; the instrumented build keeps them so the coverage report reads
/// the objects as built.
const UNSTRIPPED: [&str; 2] = ["--config", "profile.release.strip=false"];

/// The commands of the strict run, all under the coverage environment: the stale profiles and
/// workspace artifacts are removed, every workspace bin is built instrumented (the suite spawns
/// `litellm-server`, `litellm`, `litellm-pdf-worker`, the sandbox runner and `xtask` from next to
/// its own executable, and `cargo test` alone builds only the test package's bins), then the suite
/// is listed and run once in the same target directory.
pub struct StrictRunCommands {
    pub clean: Command,
    pub bins: Command,
    pub list: Command,
    pub run: Command,
}

fn covered_cargo(root: &Path, env: &[(String, String)], args: &[&str]) -> Command {
    let mut command = child_command("cargo", args, root);
    command.envs(env.iter().map(|(key, value)| (key, value)));
    command
}

pub fn strict_run_commands(root: &Path, env: &[(String, String)]) -> StrictRunCommands {
    let test: Vec<&str> = ["test", "--release", "--test", "test_suite"]
        .into_iter()
        .chain(UNSTRIPPED)
        .collect();
    let list: Vec<&str> = test.iter().copied().chain(["--", "--list"]).collect();
    let bins: Vec<&str> = ["build", "--release", "--workspace", "--bins"]
        .into_iter()
        .chain(UNSTRIPPED)
        .collect();
    StrictRunCommands {
        clean: covered_cargo(root, env, &["llvm-cov", "clean", "--workspace"]),
        bins: covered_cargo(root, env, &bins),
        list: covered_cargo(root, env, &list),
        run: covered_cargo(root, env, &test),
    }
}

/// The JSON summary of the profiles the strict run wrote, read under the same coverage environment.
pub fn coverage_report_command(root: &Path, env: &[(String, String)]) -> Command {
    covered_cargo(
        root,
        env,
        &[
            "llvm-cov",
            "report",
            "--release",
            "--json",
            "--summary-only",
        ],
    )
}

pub fn strict_run_stage(ctx: &Context, run_dir: &Path) -> StageResult {
    let outcome = (|| -> Result<(bool, Run), XtaskError> {
        std::fs::create_dir_all(run_dir)?;
        let commands = strict_run_commands(&ctx.root, &coverage_env(&ctx.root)?);
        for (stage_step, command) in [("clean", commands.clean), ("bins", commands.bins)] {
            let outcome = run_checked(Stage::StrictRun, command);
            if !outcome.ok {
                return Err(XtaskError::Release(format!(
                    "{stage_step}: {}",
                    outcome.detail
                )));
            }
        }
        capture(commands.list, &run_dir.join("list.txt"))?;
        let ran = capture(commands.run, &run_dir.join("run.txt"))?;
        let skipped = ctx.root.join(STALE_SKIPPED_PATH);
        let skipped_target = run_dir.join(SKIPPED_FILE);
        if skipped.exists() {
            std::fs::copy(&skipped, &skipped_target)?;
        }
        let run = load_run(
            &run_dir.join("list.txt"),
            &run_dir.join("run.txt"),
            skipped_target.exists().then_some(skipped_target.as_path()),
        )?;
        Ok((ran, run))
    })();
    match outcome {
        Ok((ran, run)) => {
            let findings = check_skipped(&run, OPPORTUNISTIC_REASON);
            let failed = totals(&run).failed;
            result(
                Stage::StrictRun,
                ran && findings.is_empty() && failed == 0,
                format!("{failed} failed, {} disallowed skips", findings.len()),
            )
        }
        Err(err) => result(Stage::StrictRun, false, err.to_string()),
    }
}

pub fn coverage_stage(ctx: &Context) -> StageResult {
    let summary = ctx.out.join("llvm_cov_summary.json");
    let outcome = (|| -> Result<bool, XtaskError> {
        std::fs::create_dir_all(&ctx.out)?;
        capture(
            coverage_report_command(&ctx.root, &coverage_env(&ctx.root)?),
            &summary,
        )
    })();
    match outcome {
        Ok(true) => run_checked(
            Stage::Coverage,
            child_command(
                &xtask_exe()
                    .map_or_else(|_| "xtask".to_owned(), |p| p.to_string_lossy().into_owned()),
                &[
                    "coverage-gate",
                    "--summary",
                    &summary.to_string_lossy(),
                    "--exceptions",
                    "docs/parity/coverage_exceptions.toml",
                ],
                &ctx.root,
            ),
        ),
        Ok(false) => result(Stage::Coverage, false, "cargo llvm-cov report failed"),
        Err(err) => result(Stage::Coverage, false, err.to_string()),
    }
}

/// The run in progress as evidence: its libtest files exist after the strict run, its `report.json`
/// only after the report stage, so the start time and the source tip come from the gate itself.
pub fn current_run_artifact(
    ctx: &Context,
    run_dir: &Path,
    started_at: Timestamp,
    head: &str,
) -> Result<RunArtifact, XtaskError> {
    build_run_artifact(&ctx.root, run_dir, head, started_at, source_tip(&ctx.root)?)
}

pub fn parity_stage(
    ctx: &Context,
    run_dir: &Path,
    started_at: Timestamp,
    head: &str,
) -> (StageResult, Vec<String>) {
    let current = match current_run_artifact(ctx, run_dir, started_at, head) {
        Ok(current) => current,
        Err(err) => return (result(Stage::Parity, false, err.to_string()), Vec::new()),
    };
    let args = ParityArgs {
        profile: ctx.profile,
        design: ctx.root.join(DESIGN_PATH),
        ledger: ctx.root.join(LEDGER_PATH),
        runs: ctx.runs.clone(),
        against: None,
        rc_report: ctx.rc_report.clone(),
        out: None,
    };
    match run_parity(&ctx.root, &args, started_at, Some(current)) {
        Ok(report) => (
            result(
                Stage::Parity,
                !report.blocking(),
                format!("{} accepted, {} open", report.accepted, report.open.len()),
            ),
            report.open,
        ),
        Err(err) => (result(Stage::Parity, false, err.to_string()), Vec::new()),
    }
}

pub fn strict_scan_stage(ctx: &Context) -> StageResult {
    match strict_scan(&ctx.root) {
        Ok(violations) => result(
            Stage::StrictScan,
            violations.is_empty(),
            format!("{} violations", violations.len()),
        ),
        Err(err) => result(Stage::StrictScan, false, err.to_string()),
    }
}

fn newest_results_dir(root: &Path) -> Result<Option<PathBuf>, XtaskError> {
    let dir = root.join(BENCH_RESULTS_DIR);
    if !dir.is_dir() {
        return Ok(None);
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(dir)?
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .map(|entry| entry.path())
        .filter(|path| path.join("verdict.toml").is_file())
        .collect();
    dirs.sort();
    Ok(dirs.pop())
}

pub fn bench_verdicts_stage(ctx: &Context, head: &str) -> StageResult {
    let outcome = (|| -> Result<String, XtaskError> {
        let dir = newest_results_dir(&ctx.root)?.ok_or_else(|| {
            XtaskError::Bench("no benchmark verdict under docs/bench/results".to_owned())
        })?;
        let verdict = Verdict::from_toml(&std::fs::read_to_string(dir.join("verdict.toml"))?)?;
        if verdict.attestation.is_none() {
            return Err(XtaskError::Bench(
                "the verdict has no attestation".to_owned(),
            ));
        }
        let gate_set = verdict.gate_set_problems();
        if !gate_set.is_empty() {
            return Err(XtaskError::Bench(format!(
                "the verdict is not complete: {}",
                gate_set.join(", ")
            )));
        }
        if !verdict.all_pass() {
            return Err(XtaskError::Bench("not every gate passed".to_owned()));
        }
        if !tip_valid(&ctx.root, &verdict.source_tip, head)? {
            return Err(XtaskError::Bench(
                "the verdict source tip is not valid for HEAD".to_owned(),
            ));
        }
        Ok(dir.display().to_string())
    })();
    match outcome {
        Ok(dir) => result(Stage::BenchVerdicts, true, dir),
        Err(err) => result(
            Stage::BenchVerdicts,
            ctx.profile == Profile::Rc,
            err.to_string(),
        ),
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveDebt {
    pub test: String,
    pub group: String,
    /// Who provides the environment and runs the case (ruling 57: the user).
    pub owner: String,
    /// Why the case cannot run here: the missing environment or credential.
    pub reason: String,
    #[serde(default)]
    pub waived_by: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLiveDebts {
    #[serde(default)]
    debt: Vec<LiveDebt>,
}

pub fn parse_live_debts(text: &str) -> Result<Vec<LiveDebt>, XtaskError> {
    let raw: RawLiveDebts = toml::from_str(text)
        .map_err(|err| XtaskError::Parity(format!("{LIVE_DEBTS_PATH}: {err}")))?;
    let mut seen = std::collections::BTreeSet::new();
    for debt in &raw.debt {
        if [&debt.test, &debt.group, &debt.owner, &debt.reason]
            .iter()
            .any(|field| field.trim().is_empty())
        {
            return Err(XtaskError::Parity(format!(
                "{LIVE_DEBTS_PATH}: a debt has an empty test id, group, owner or reason"
            )));
        }
        if !seen.insert(debt.test.as_str()) {
            return Err(XtaskError::Parity(format!(
                "{LIVE_DEBTS_PATH}: duplicate test id `{}`",
                debt.test
            )));
        }
    }
    Ok(raw.debt)
}

/// Debts that are not paid: the test is not in the list of any run, or it has no passing, listed and
/// unskipped result in a run on a valid source tip, or it names a waiver record that does not exist.
/// A waived debt with a matching record is not a finding. Findings block in cutover and only report in rc.
pub fn live_debts_findings(
    debts: &[LiveDebt],
    runs: &[RunArtifact],
    waivers: &[Waiver],
    profile: Profile,
) -> Vec<ParityFinding> {
    let blocking = profile == Profile::Cutover;
    let finding = |rule, debt: &LiveDebt, detail: String| ParityFinding {
        rule,
        row: Some(debt.group.clone()),
        detail,
        blocking,
    };
    debts
        .iter()
        .filter_map(|debt| {
            if !runs.iter().any(|run| run.run.listed.contains(&debt.test)) {
                return Some(finding(
                    ParityRule::R3EvidenceMissing,
                    debt,
                    format!("live debt `{}` is not in the test list of any run", debt.test),
                ));
            }
            if !debt.waived_by.is_empty() {
                return (!waivers.iter().any(|waiver| waiver.row == debt.waived_by)).then(|| {
                    finding(
                        ParityRule::R4NoWaiver,
                        debt,
                        format!(
                            "live debt `{}` names waiver `{}` which is not in waivers.toml",
                            debt.test, debt.waived_by
                        ),
                    )
                });
            }
            let paid = runs
                .iter()
                .any(|run| run.tip_valid && passed_in(&run.run, &debt.test));
            (!paid).then(|| {
                finding(
                    ParityRule::R3TestNotPassed,
                    debt,
                    format!(
                        "live debt `{}` has no passing, listed, unskipped run on a valid source tip",
                        debt.test
                    ),
                )
            })
        })
        .collect()
}

/// The start of every `skipped.tsv` reason that names a missing recorded sample: a replay cell of the
/// adr_010 gate (`fixtures/replay/`), which is recorded, not a live debt.
pub const REPLAY_SAMPLE_REASON_PREFIX: &str = "missing: recorded sample";

/// Skip rows the live debts cannot account for, in every run and in every profile (they block in rc
/// too: a skip id that is not the libtest id would let the debt count as paid). A row whose id is not
/// in the run's test list was written under a hand-typed id that differs from the test path; a row of
/// a live dependency (not the opportunistic reason, not a replay sample) whose id names no debt is a
/// live case missing from `live_debts.toml`.
pub fn live_skip_findings(debts: &[LiveDebt], runs: &[RunArtifact]) -> Vec<ParityFinding> {
    let finding = |detail: String| ParityFinding {
        rule: ParityRule::R5Orphan,
        row: None,
        detail,
        blocking: true,
    };
    runs.iter()
        .flat_map(|run| run.run.skipped.iter().map(move |skip| (run, skip)))
        .filter_map(|(run, skip)| {
            if !run.run.listed.contains(&skip.test) {
                return Some(finding(format!(
                    "skip row `{}` names no test of the run's test list: the skip id is not the libtest id",
                    skip.test
                )));
            }
            let live = skip.reason != OPPORTUNISTIC_REASON
                && !skip.reason.starts_with(REPLAY_SAMPLE_REASON_PREFIX);
            (live && !debts.iter().any(|debt| debt.test == skip.test)).then(|| {
                finding(format!(
                    "live skip `{}` ({}) matches no debt in {LIVE_DEBTS_PATH}",
                    skip.test, skip.reason
                ))
            })
        })
        .collect()
}

pub fn load_live_debts(root: &Path) -> Result<Vec<LiveDebt>, XtaskError> {
    parse_live_debts(&std::fs::read_to_string(root.join(LIVE_DEBTS_PATH))?)
}

/// Reads the debts, the waivers, the runs given with `--runs` and the run in progress.
pub fn live_debts_stage(
    ctx: &Context,
    run_dir: &Path,
    started_at: Timestamp,
    head: &str,
) -> StageResult {
    let outcome = (|| -> Result<(usize, Vec<ParityFinding>, Vec<ParityFinding>), XtaskError> {
        let debts = load_live_debts(&ctx.root)?;
        let approvers = load_approvers(&ctx.root.join(APPROVERS_PATH), false)?;
        let waivers = load_waivers(&ctx.root.join(WAIVERS_PATH), &approvers)?;
        let mut runs = ctx
            .runs
            .iter()
            .map(|dir| load_run_artifact(&ctx.root, dir, head))
            .collect::<Result<Vec<_>, _>>()?;
        runs.push(current_run_artifact(ctx, run_dir, started_at, head)?);
        let unpaid = live_debts_findings(&debts, &runs, &waivers, ctx.profile);
        let skips = live_skip_findings(&debts, &runs);
        Ok((debts.len(), unpaid, skips))
    })();
    match outcome {
        Ok((total, unpaid, skips)) => result(
            Stage::LiveDebts,
            !unpaid.iter().chain(&skips).any(|finding| finding.blocking),
            format!(
                "{total} debts, {} unpaid, {} unaccounted skips",
                unpaid.len(),
                skips.len()
            ),
        ),
        Err(err) => result(Stage::LiveDebts, false, err.to_string()),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrillEntry {
    pub case: String,
    pub artifact: String,
}

/// One committed drill record, `docs/release/drills/<date>.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrillRecord {
    pub source_tip: String,
    pub environment: String,
    pub date: jiff::civil::Date,
    #[serde(default)]
    pub drills: Vec<DrillEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RequiredDrills {
    cases: Vec<String>,
}

/// What the drill records of a checkout cover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrillCoverage {
    pub records: usize,
    pub stale_records: usize,
    pub missing: Vec<String>,
}

fn drill_error(message: impl std::fmt::Display) -> XtaskError {
    XtaskError::Drill(message.to_string())
}

fn artifact_is_inside(root: &Path, artifact: &str) -> bool {
    let path = Path::new(artifact);
    path.is_relative()
        && !path
            .components()
            .any(|part| matches!(part, std::path::Component::ParentDir))
        && root.join(path).is_file()
}

fn load_drill_record(root: &Path, path: &Path) -> Result<DrillRecord, XtaskError> {
    let record: DrillRecord = toml::from_str(&std::fs::read_to_string(path)?)
        .map_err(|err| drill_error(format!("{}: {err}", path.display())))?;
    let stem = path.file_stem().and_then(OsStr::to_str).unwrap_or_default();
    if stem != record.date.to_string() {
        return Err(drill_error(format!(
            "{}: the file name is not the record date {}",
            path.display(),
            record.date
        )));
    }
    if record.environment.trim().is_empty() || record.drills.is_empty() {
        return Err(drill_error(format!(
            "{}: the record has no environment or no drill",
            path.display()
        )));
    }
    for entry in &record.drills {
        if !artifact_is_inside(root, &entry.artifact) {
            return Err(drill_error(format!(
                "{}: artifact `{}` of `{}` is not an existing file inside the repository",
                path.display(),
                entry.artifact,
                entry.case
            )));
        }
    }
    Ok(record)
}

/// Loads every record of `docs/release/drills`, ignores the ones whose source tip is not valid for
/// `head`, and lists the cases of `docs/parity/required_drills.toml` that no valid record covers.
/// A malformed record, or one whose artifact is missing, is an error and never silently skipped.
pub fn check_drill_records(root: &Path, head: &str) -> Result<DrillCoverage, XtaskError> {
    let required: RequiredDrills =
        toml::from_str(&std::fs::read_to_string(root.join(REQUIRED_DRILLS_PATH))?)
            .map_err(|err| drill_error(format!("{REQUIRED_DRILLS_PATH}: {err}")))?;
    if required.cases.is_empty() {
        return Err(drill_error(format!("{REQUIRED_DRILLS_PATH} lists no case")));
    }
    let dir = root.join(DRILL_RECORDS_DIR);
    let mut paths: Vec<PathBuf> = if dir.is_dir() {
        std::fs::read_dir(&dir)?
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .map(|entry| entry.path())
            .filter(|path| path.extension() == Some(OsStr::new("toml")))
            .collect()
    } else {
        Vec::new()
    };
    paths.sort();
    let mut covered = std::collections::BTreeSet::new();
    let mut stale_records = 0;
    for path in &paths {
        let record = load_drill_record(root, path)?;
        if tip_valid(root, &record.source_tip, head)? {
            covered.extend(record.drills.into_iter().map(|entry| entry.case));
        } else {
            stale_records += 1;
        }
    }
    Ok(DrillCoverage {
        records: paths.len(),
        stale_records,
        missing: required
            .cases
            .into_iter()
            .filter(|case| !covered.contains(case))
            .collect(),
    })
}

/// Missing coverage is a finding that blocks in cutover and only reports in rc; an unreadable or
/// malformed record fails in both profiles.
pub fn drill_records_stage(ctx: &Context, head: &str) -> StageResult {
    match check_drill_records(&ctx.root, head) {
        Ok(coverage) if coverage.missing.is_empty() => result(
            Stage::DrillRecords,
            true,
            format!(
                "{} records, {} stale",
                coverage.records, coverage.stale_records
            ),
        ),
        Ok(coverage) => result(
            Stage::DrillRecords,
            ctx.profile == Profile::Rc,
            format!(
                "{} records, {} stale, no valid record for: {}",
                coverage.records,
                coverage.stale_records,
                coverage.missing.join(", ")
            ),
        ),
        Err(err) => result(Stage::DrillRecords, false, err.to_string()),
    }
}

pub fn image_scan_stage(ctx: &Context) -> (StageResult, Vec<String>) {
    let digests: Vec<String> = ctx
        .images
        .iter()
        .filter_map(|tar| std::fs::read(tar).ok())
        .map(|bytes| sha256_hex(&bytes))
        .collect();
    if ctx.images.len() != digests.len() {
        return (
            result(Stage::ImageScan, false, "an image tar could not be read"),
            digests,
        );
    }
    let exe = xtask_exe().map_or_else(|_| "xtask".to_owned(), |p| p.to_string_lossy().into_owned());
    let failures: Vec<String> = ctx
        .images
        .iter()
        .map(|tar| {
            run_checked(
                Stage::ImageScan,
                child_command(
                    &exe,
                    &["zero-python", "--image", &tar.to_string_lossy()],
                    &ctx.root,
                ),
            )
        })
        .filter(|outcome| !outcome.ok)
        .map(|outcome| outcome.detail)
        .collect();
    (
        result(Stage::ImageScan, failures.is_empty(), failures.join("; ")),
        digests,
    )
}

pub fn assemble_report(
    ctx: &Context,
    started_at: Timestamp,
    stages: Vec<StageResult>,
    run: &Run,
    open_rows: Vec<String>,
    image_digests: Vec<String>,
    cutover: Option<Cutover>,
) -> Result<Report, XtaskError> {
    Ok(Report {
        source_tip: source_tip(&ctx.root)?,
        head: git_text(&ctx.root, &["rev-parse", "HEAD"])?
            .trim()
            .to_owned(),
        profile: ctx.profile,
        started_at: started_at.to_string(),
        image_digests,
        config_sha256: file_digests(&ctx.root.join(CONFIG_DIR))?,
        sdk_locks: sdk_lock_versions(&std::fs::read_to_string(ctx.root.join(SDK_LOCK_PATH))?)?,
        catalog_sha256: sha256_hex(&std::fs::read(ctx.root.join(CATALOG_PATH))?),
        stages,
        totals: totals(run),
        skipped: run.skipped.clone(),
        waivers: Vec::new(),
        n_min: None,
        replay_samples: None,
        open_rows,
        cutover,
    })
}

pub fn run_gate(ctx: &Context) -> Result<Vec<StageResult>, XtaskError> {
    let started_at = Timestamp::now();
    let run_dir = ctx
        .out
        .join(started_at.strftime("%Y%m%dT%H%M%SZ").to_string());
    let head = git_text(&ctx.root, &["rev-parse", "HEAD"])?
        .trim()
        .to_owned();
    let mut stages = Vec::new();
    let mut open_rows = Vec::new();
    let mut digests = Vec::new();
    for stage in plan(ctx.profile) {
        let outcome = match stage {
            Stage::Preconditions => preconditions(ctx),
            Stage::Static => static_stage(ctx),
            Stage::Build => build_stage(ctx),
            Stage::StrictRun => strict_run_stage(ctx, &run_dir),
            Stage::Coverage => coverage_stage(ctx),
            Stage::Parity => {
                let (outcome, open) = parity_stage(ctx, &run_dir, started_at, &head);
                open_rows = open;
                outcome
            }
            Stage::StrictScan => strict_scan_stage(ctx),
            Stage::ReplayGate => run_checked(
                Stage::ReplayGate,
                child_command(&xtask_exe()?.to_string_lossy(), &["replay-gate"], &ctx.root),
            ),
            Stage::BenchVerdicts => bench_verdicts_stage(ctx, &head),
            Stage::DrillRecords => drill_records_stage(ctx, &head),
            Stage::LiveDebts => live_debts_stage(ctx, &run_dir, started_at, &head),
            Stage::ImageScan => {
                let (outcome, found) = image_scan_stage(ctx);
                digests = found;
                outcome
            }
            Stage::Report => {
                let run = load_run(
                    &run_dir.join("list.txt"),
                    &run_dir.join("run.txt"),
                    run_dir
                        .join(SKIPPED_FILE)
                        .exists()
                        .then(|| run_dir.join(SKIPPED_FILE))
                        .as_deref(),
                )?;
                let (version_ga, problems) = cutover_inputs(ctx);
                let state = (ctx.profile == Profile::Cutover)
                    .then(|| cutover(&stages, &open_rows, version_ga));
                let report = assemble_report(
                    ctx,
                    started_at,
                    stages.clone(),
                    &run,
                    open_rows.clone(),
                    digests.clone(),
                    state,
                )?;
                write_report(&report, &run_dir)?;
                match state
                    .map(|s| s.failing())
                    .filter(|failing| !failing.is_empty())
                {
                    Some(failing) => result(
                        Stage::Report,
                        false,
                        format!(
                            "cutover not green: {}; {}",
                            failing.join(", "),
                            problems.join("; ")
                        ),
                    ),
                    None => result(Stage::Report, true, run_dir.display().to_string()),
                }
            }
        };
        stages.push(outcome);
    }
    Ok(stages)
}
