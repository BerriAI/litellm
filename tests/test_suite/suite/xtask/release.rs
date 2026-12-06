use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

use ::xtask::parity::gate::{Evaluation, ParityRule, Profile, RunArtifact, evaluate};
use ::xtask::parity::ledger::{Approvers, Ledger, Waiver};
use ::xtask::parity::ratchet::load_rc_report;
use ::xtask::parity::results::{Run, SkipRow, TestOutcome};
use ::xtask::parity::rows::{Row, RowId, RowStatus};
use ::xtask::release::{
    CARGO_STATIC, Context, LiveDebt, OPPORTUNISTIC_REASON, REPLAY_SAMPLE_REASON_PREFIX, Report,
    SKIPPED_FILE, Stage, StageResult, TEST_MODE_VARIABLE, Totals, XTASK_STATIC,
    check_cleanup_attestation, check_drill_records, check_skipped, check_test_args, child_command,
    coverage_report_command, cutover, drill_records_stage, interpreter_violation,
    live_debts_findings, live_debts_stage, live_skip_findings, load_live_debts, parity_stage,
    parse_live_debts, parse_show_env, path_has_python, plan, post_cutover_check, preconditions,
    remove_stale_skipped, sdk_lock_versions, strict_run_commands, workspace_version_is_ga,
    write_report,
};
use ::xtask::replay::scan_bytes;
use ::xtask::repo::tip_valid;
use jiff::Timestamp;
use litellm_test_suite::{dist_dir, workspace_root};

fn strings(args: &[&str]) -> Vec<String> {
    args.iter().map(|a| (*a).to_owned()).collect()
}

fn run_with_skip(test: &str, reason: &str) -> Run {
    Run {
        listed: [test.to_owned()].into(),
        outcomes: [(test.to_owned(), TestOutcome::Ok)].into(),
        skipped: vec![SkipRow {
            test: test.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

#[test]
fn extra_libtest_arguments_are_refused() {
    for bad in [
        &["--skip", "x"][..],
        &["--skip=x"],
        &["--exact"],
        &["--ignored"],
        &["--include-ignored"],
        &["harness::"],
    ] {
        assert!(check_test_args(&strings(bad)).is_err(), "{bad:?}");
    }
    assert!(check_test_args(&strings(&["--test-threads=4", "--nocapture"])).is_ok());
    assert!(check_test_args(&[]).is_ok());
}

#[test]
fn two_test_invocations_are_refused() {
    for profile in [Profile::Rc, Profile::Cutover] {
        let strict_runs = plan(profile)
            .into_iter()
            .filter(|stage| *stage == Stage::StrictRun)
            .count();
        assert_eq!(strict_runs, 1);
    }
}

#[test]
fn skipped_rows_other_than_the_opportunistic_reason_fail() {
    let allowed = run_with_skip("a::one", OPPORTUNISTIC_REASON);
    assert!(check_skipped(&allowed, OPPORTUNISTIC_REASON).is_empty());
    let denied = run_with_skip("a::one", "missing: SOME_VENDOR_KEY");
    let findings = check_skipped(&denied, OPPORTUNISTIC_REASON);
    assert_eq!(findings.len(), 1);
    assert!(findings[0].blocking);
}

#[test]
fn an_ok_run_with_a_skipped_row_for_the_same_test_still_fails_parity() {
    let row = Row {
        id: RowId("A1:x".to_owned()),
        status: (RowStatus::Accepted, None),
        reason_cell: None,
        enterprise: false,
        credentials_ready: None,
        marker: false,
        endpoints: Vec::new(),
    };
    let ledger = Ledger::parse(
        "[meta]\nbaseline = \"abc\"\n[[evidence]]\nid = \"e1\"\nrows = [\"A1:x\"]\ntests = [\"a::one\"]\nkind = \"replay\"\nfresh = \"hours72\"\n",
    )
    .unwrap();
    let now = Timestamp::from_second(1_800_000_000).unwrap();
    let artifact = RunArtifact {
        run: run_with_skip("a::one", OPPORTUNISTIC_REASON),
        started_at: now,
        source_tip: "tip".to_owned(),
        tip_valid: true,
    };
    let approvers = Approvers(Vec::new());
    let report = evaluate(
        &[row],
        &Evaluation {
            ledger: &ledger,
            waivers: &[],
            approvers: &approvers,
            runs: &[artifact],
            profile: Profile::Cutover,
            as_of: now,
            artifact_ok: &|_| true,
        },
    );
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.rule == ParityRule::R3TestNotPassed)
    );
}

#[test]
fn stale_skipped_file_is_removed_before_the_run() {
    let root = dist_dir("release_stale_skipped").unwrap();
    let skipped = root.join("dist/test_suite").join(SKIPPED_FILE);
    std::fs::create_dir_all(skipped.parent().unwrap()).unwrap();
    std::fs::write(&skipped, "old\tmissing: X\n").unwrap();
    assert!(remove_stale_skipped(&root).unwrap());
    assert!(!skipped.exists());
    assert!(!remove_stale_skipped(&root).unwrap());
}

#[test]
fn replay_scan_runs_in_every_profile() {
    assert!(
        XTASK_STATIC
            .iter()
            .any(|args| args.first() == Some(&"replay-scan"))
    );
    assert!(
        CARGO_STATIC
            .iter()
            .any(|args| args.first() == Some(&"clippy"))
    );
}

#[test]
fn stages_run_in_the_documented_order() {
    assert_eq!(
        plan(Profile::Cutover),
        [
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
    );
}

#[test]
fn mode_variable_is_forced_to_release_for_children() {
    let command = child_command("cargo", &["--version"], Path::new("."));
    let forced: Vec<_> = command
        .get_envs()
        .filter(|(name, _)| *name == TEST_MODE_VARIABLE)
        .collect();
    assert_eq!(forced.len(), 1);
    assert_eq!(forced[0].1, Some(std::ffi::OsStr::new("release")));
}

/// Lines as `cargo llvm-cov show-env` 0.8.2 prints them (the rustflags joined by U+001F).
const SHOW_ENV_SAMPLE: &str = "LLVM_PROFILE_FILE='/w/target/merge-final-%p-%11m.profraw'\n\
__CARGO_LLVM_COV_RUSTC_WRAPPER=1\n\
__CARGO_LLVM_COV_RUSTC_WRAPPER_RUSTFLAGS='-C\u{1f}instrument-coverage\u{1f}--cfg=coverage'\n\
RUSTC_WRAPPER=/h/.cargo/bin/cargo-llvm-cov\n\
CARGO_LLVM_COV_TARGET_DIR=/w/target\n\
QUOTED='it'\\''s'\\!\n";

#[test]
fn show_env_values_are_read_as_shell_words() {
    let env = parse_show_env(SHOW_ENV_SAMPLE).unwrap();
    let value = |key: &str| {
        env.iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value.as_str())
    };
    assert_eq!(env.len(), 6);
    assert_eq!(
        value("LLVM_PROFILE_FILE"),
        Some("/w/target/merge-final-%p-%11m.profraw")
    );
    assert_eq!(
        value("__CARGO_LLVM_COV_RUSTC_WRAPPER_RUSTFLAGS"),
        Some("-C\u{1f}instrument-coverage\u{1f}--cfg=coverage")
    );
    assert_eq!(value("RUSTC_WRAPPER"), Some("/h/.cargo/bin/cargo-llvm-cov"));
    assert_eq!(value("QUOTED"), Some("it's!"));
    for bad in [
        "NO_EQUALS_SIGN",
        "=value",
        "OPEN='unterminated",
        "TRAILING=\\",
    ] {
        assert!(parse_show_env(bad).is_err(), "{bad}");
    }
}

fn args_of(command: &Command) -> Vec<String> {
    command
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect()
}

fn carries_env(command: &Command, env: &[(String, String)]) -> bool {
    let set: Vec<(String, String)> = command
        .get_envs()
        .filter_map(|(name, value)| {
            value.map(|value| {
                (
                    name.to_string_lossy().into_owned(),
                    value.to_string_lossy().into_owned(),
                )
            })
        })
        .collect();
    env.iter().all(|pair| set.contains(pair))
        && set.contains(&(TEST_MODE_VARIABLE.to_owned(), "release".to_owned()))
}

#[test]
fn the_strict_run_builds_every_workspace_bin_instrumented_next_to_the_suite() {
    let env = parse_show_env(SHOW_ENV_SAMPLE).unwrap();
    let commands = strict_run_commands(Path::new("."), &env);
    let unstripped = ["--config", "profile.release.strip=false"];
    assert_eq!(
        args_of(&commands.clean),
        ["llvm-cov", "clean", "--workspace"]
    );
    let bins = args_of(&commands.bins);
    assert_eq!(bins[..4], ["build", "--release", "--workspace", "--bins"]);
    assert_eq!(bins[4..], unstripped);
    let test = ["test", "--release", "--test", "test_suite"];
    let run = args_of(&commands.run);
    assert_eq!(run[..4], test);
    assert_eq!(run[4..], unstripped);
    let list = args_of(&commands.list);
    assert_eq!(list[..6], run[..]);
    assert_eq!(list[6..], ["--", "--list"]);
    // One target directory for all: the bins land next to the test executable that spawns them.
    for command in [
        &commands.clean,
        &commands.bins,
        &commands.list,
        &commands.run,
    ] {
        assert_eq!(command.get_program(), "cargo");
        assert!(carries_env(command, &env), "{:?}", args_of(command));
        assert!(
            !args_of(command)
                .iter()
                .any(|arg| arg.starts_with("--target-dir")),
            "{:?}",
            args_of(command)
        );
    }
    let report = coverage_report_command(Path::new("."), &env);
    assert_eq!(
        args_of(&report),
        [
            "llvm-cov",
            "report",
            "--release",
            "--json",
            "--summary-only"
        ]
    );
    assert!(carries_env(&report, &env));
}

fn path_with_interpreter(case: &str, name: &str) -> OsString {
    let dir = dist_dir(case).unwrap();
    for entry in std::fs::read_dir(&dir).unwrap().flatten() {
        std::fs::remove_file(entry.path()).ok();
    }
    std::fs::write(dir.join(name), "#!/bin/sh\n").unwrap();
    std::env::join_paths([dir]).unwrap()
}

#[test]
fn cutover_precondition_fails_when_an_interpreter_is_on_the_path() {
    let name = format!("py{}", "thon3");
    let path = path_with_interpreter("release_interpreter_path", &name);
    assert!(path_has_python(&path).is_some());
    let found = interpreter_violation(Profile::Cutover, &path).unwrap();
    assert_eq!(found.file_name().unwrap().to_string_lossy(), name);
}

#[test]
fn rc_profile_does_not_require_an_interpreter_free_path() {
    let name = format!("py{}", "thon3.12");
    let path = path_with_interpreter("release_interpreter_path_rc", &name);
    assert!(path_has_python(&path).is_some());
    assert!(interpreter_violation(Profile::Rc, &path).is_none());
}

#[test]
fn unrelated_executables_are_not_interpreters() {
    let path = path_with_interpreter("release_interpreter_path_other", "pythonic-tool");
    assert!(path_has_python(&path).is_none());
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=alice",
            "-c",
            "user.email=a@example.invalid",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap().trim().to_owned()
}

fn repo(case: &str) -> PathBuf {
    let dir = workspace_root().join("dist/test_suite").join(case);
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).unwrap();
    git(&dir, &["init", "-q"]);
    dir
}

fn commit(dir: &Path, rel: &str, body: &str) -> String {
    let path = dir.join(rel);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, body).unwrap();
    git(dir, &["add", rel]);
    git(dir, &["commit", "-q", "-m", rel]);
    git(dir, &["rev-parse", "HEAD"])
}

#[test]
fn artifacts_with_an_invalid_source_tip_are_refused() {
    let dir = repo("release_tip_validity");
    let recorded = commit(&dir, "crates/a/src/lib.rs", "one");
    let after_artifact = commit(&dir, "docs/bench/results/2026-12-01/verdict.toml", "x");
    assert!(tip_valid(&dir, &recorded, &after_artifact).unwrap());
    let after_source = commit(&dir, "crates/a/src/lib.rs", "two");
    assert!(!tip_valid(&dir, &recorded, &after_source).unwrap());
}

#[test]
fn records_on_the_bumped_rc_tip_stay_valid_and_records_from_before_the_bump_are_stale() {
    let dir = repo("release_tip_after_version_bump");
    let before_bump = commit(
        &dir,
        "Cargo.toml",
        "[workspace.package]\nversion = \"0.9.0\"\n",
    );
    let rc_tip = commit(
        &dir,
        "Cargo.toml",
        "[workspace.package]\nversion = \"1.0.0\"\n",
    );
    commit(&dir, "docs/release/drills/2027-01-20.toml", "drill");
    commit(
        &dir,
        "docs/bench/results/2027-01-21/verdict.toml",
        "verdict",
    );
    let head = commit(&dir, "docs/release/cleanup-attestation.toml", "attested");
    assert!(tip_valid(&dir, &rc_tip, &head).unwrap());
    assert!(!tip_valid(&dir, &before_bump, &head).unwrap());
}

#[test]
fn dirty_tree_is_refused_in_cutover_profile() {
    let dir = repo("release_dirty_tree");
    commit(&dir, "crates/a/src/lib.rs", "one");
    std::fs::write(dir.join("crates/a/src/lib.rs"), "dirty").unwrap();
    let ctx = Context {
        root: dir,
        profile: Profile::Cutover,
        out: PathBuf::from("dist/release"),
        runs: Vec::new(),
        rc_report: None,
        images: Vec::new(),
    };
    let outcome = preconditions(&ctx);
    assert_eq!(outcome.stage, Stage::Preconditions);
    assert!(!outcome.ok);
    assert!(outcome.detail.contains("dirty"), "{}", outcome.detail);
}

/// A clean checkout whose workspace (and so `litellm-client`, which takes the workspace version)
/// is at `version` and whose admin OpenAPI document speaks `/admin/v<api>`.
fn release_checkout(case: &str, version: &str, api: u64) -> PathBuf {
    let dir = repo(case);
    commit(
        &dir,
        "Cargo.toml",
        &format!("[workspace]\nmembers = []\n\n[workspace.package]\nversion = \"{version}\"\n"),
    );
    commit(
        &dir,
        ::xtask::openapi_client::DEFAULT_SPEC,
        &format!(
            "{{\"openapi\": \"3.1.0\", \"paths\": {{\"/admin/v{api}/keys\": {{}}, \"/admin/v{api}/teams/{{id}}\": {{}}}}}}"
        ),
    );
    dir
}

/// Plan P12 Task 39b (D11, P11 OD-12): `release-gate --profile cutover` refuses while
/// `release-check` would still print the `0.y.z` pre-release note. The Preconditions stage fails
/// naming the pre-release client, and the cutover condition `version_ga` is false.
#[test]
fn cutover_precondition_fails_while_the_client_version_is_pre_1_0() {
    let dir = release_checkout("release_cutover_pre_1_0", "0.9.4", 1);
    let outcome = preconditions(&context(dir.clone(), Profile::Cutover));
    assert_eq!(outcome.stage, Stage::Preconditions);
    assert!(!outcome.ok);
    assert!(
        outcome.detail.contains("0.9.4") && outcome.detail.contains("pre-release"),
        "the precondition names the pre-release client: {}",
        outcome.detail
    );
    let manifest = std::fs::read_to_string(dir.join("Cargo.toml")).unwrap();
    assert!(!workspace_version_is_ga(&manifest).unwrap());
    let stages: Vec<StageResult> = plan(Profile::Cutover)
        .into_iter()
        .map(|stage| StageResult {
            stage,
            ok: stage != Stage::Preconditions,
            detail: String::new(),
        })
        .collect();
    let state = cutover(&stages, &[], false);
    assert!(!state.all_green());
    assert_eq!(state.failing(), ["python_free_path", "version_ga"]);
}

/// The other half of Task 39b: from 1.0.0 on the client major must equal the `/admin/v<N>` major.
/// A client at the API's major raises no client finding in the cutover Preconditions; a client at
/// another major is refused there like a pre-release one.
#[test]
fn cutover_precondition_passes_when_client_major_equals_the_admin_api_major() {
    let agreeing = preconditions(&context(
        release_checkout("release_cutover_client_agrees", "1.0.0", 1),
        Profile::Cutover,
    ));
    assert!(
        !agreeing.detail.contains("litellm-client"),
        "a client at the API major raises no client finding: {}",
        agreeing.detail
    );
    let manifest = "[workspace.package]\nversion = \"1.0.0\"\n";
    assert!(workspace_version_is_ga(manifest).unwrap());

    let disagreeing = preconditions(&context(
        release_checkout("release_cutover_client_disagrees", "2.0.0", 1),
        Profile::Cutover,
    ));
    assert!(!disagreeing.ok);
    assert!(
        disagreeing
            .detail
            .contains("client major 2 differs from the API path major 1"),
        "a client at another major is refused: {}",
        disagreeing.detail
    );
}

fn sample_report() -> Report {
    Report {
        source_tip: "aaaa".to_owned(),
        head: "bbbb".to_owned(),
        profile: Profile::Rc,
        started_at: "2026-12-01T00:00:00Z".to_owned(),
        image_digests: vec!["sha256:1".to_owned()],
        config_sha256: vec![("a.toml".to_owned(), "11".to_owned())],
        sdk_locks: vec![("openai".to_owned(), "7.41.0".to_owned())],
        catalog_sha256: "22".to_owned(),
        stages: vec![StageResult {
            stage: Stage::Build,
            ok: true,
            detail: String::new(),
        }],
        totals: Totals {
            passed: 3,
            failed: 0,
            ignored: 1,
            skipped: 1,
        },
        skipped: vec![SkipRow {
            test: "t".to_owned(),
            reason: OPPORTUNISTIC_REASON.to_owned(),
        }],
        waivers: vec!["A1:x approved by lead".to_owned()],
        n_min: Some(10),
        replay_samples: Some(20),
        open_rows: vec!["A1:y".to_owned()],
        cutover: None,
    }
}

fn written(case: &str) -> (PathBuf, serde_json::Value, String) {
    let dir = dist_dir(case).unwrap();
    write_report(&sample_report(), &dir).unwrap();
    let json = serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
    let markdown = std::fs::read_to_string(dir.join("report.md")).unwrap();
    (dir, json, markdown)
}

#[test]
fn report_carries_every_field_the_design_names() {
    let (_, json, markdown) = written("release_report_fields");
    for key in [
        "source_tip",
        "head",
        "profile",
        "image_digests",
        "config_sha256",
        "sdk_locks",
        "catalog_sha256",
        "stages",
        "totals",
        "skipped",
        "waivers",
        "n_min",
        "replay_samples",
        "open_rows",
        "cutover",
    ] {
        assert!(json.get(key).is_some(), "{key}");
    }
    assert_eq!(json["stages"][0]["stage"], "build");
    assert!(markdown.contains("A1:x approved by lead"));
    assert!(markdown.ends_with("- A1:x approved by lead\n"));
}

#[test]
fn sdk_lock_versions_come_from_the_lock_file() {
    let lock =
        std::fs::read_to_string(workspace_root().join("tests/test_suite/sdk/package-lock.json"))
            .unwrap();
    let versions = sdk_lock_versions(&lock).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&lock).unwrap();
    for (name, version) in &versions {
        assert_eq!(
            parsed["packages"][format!("node_modules/{name}")]["version"],
            version.as_str()
        );
    }
    assert!(versions.iter().any(|(name, _)| name == "openai"));
    assert!(sdk_lock_versions("{}").is_err());
}

#[test]
fn report_never_contains_a_database_url_or_secret_pattern() {
    let (dir, _, _) = written("release_report_secrets");
    for file in ["report.json", "report.md"] {
        let bytes = std::fs::read(dir.join(file)).unwrap();
        assert!(scan_bytes(&bytes).is_empty(), "{file}");
    }
}

#[test]
fn rc_report_round_trips_into_the_ratchet_rc_report() {
    let (dir, _, _) = written("release_rc_round_trip");
    let loaded = load_rc_report(&dir.join("report.json")).unwrap();
    assert_eq!(loaded.source_tip, "aaaa");
    assert_eq!(loaded.head_at_report, "bbbb");
}

mod cutover_state {
    use super::*;

    fn stage(stage: Stage, ok: bool) -> StageResult {
        StageResult {
            stage,
            ok,
            detail: String::new(),
        }
    }

    fn all_stages_ok() -> Vec<StageResult> {
        plan(Profile::Cutover)
            .into_iter()
            .map(|s| stage(s, true))
            .collect()
    }

    const ATTESTED: &str = "expected = [\"production\"]\n\n[[environment]]\nname = \"production\"\nchecked_by = \"lead\"\nchecked_at = \"2026-12-20\"\npython_instances = 0\npython_images = 0\npython_deploy_configs = 0\npython_ops_scripts = 0\n";

    #[test]
    fn cutover_profile_fails_while_any_row_is_open() {
        let green = cutover(&all_stages_ok(), &[], true);
        assert!(green.all_green(), "{:?}", green.failing());
        let open = cutover(&all_stages_ok(), &["A1:x".to_owned()], true);
        assert!(!open.no_open_rows);
        assert_eq!(open.failing(), ["no_open_rows"]);
        let mut stages = all_stages_ok();
        for s in &mut stages {
            if s.stage == Stage::Parity {
                s.ok = false;
            }
        }
        let parity_failed = cutover(&stages, &[], true);
        assert!(!parity_failed.no_open_rows && !parity_failed.artifacts_valid);
    }

    #[test]
    fn every_condition_is_read_from_its_own_stage_and_a_missing_stage_is_not_ok() {
        for (failing_stage, condition) in [
            (Stage::StrictRun, "gates_green"),
            (Stage::Coverage, "gates_green"),
            (Stage::ReplayGate, "replay_fresh"),
            (Stage::BenchVerdicts, "bench_conforming"),
            (Stage::DrillRecords, "drills_recorded"),
            (Stage::LiveDebts, "live_debts_cleared"),
            (Stage::ImageScan, "python_free_path"),
            (Stage::Preconditions, "python_free_path"),
        ] {
            let mut stages = all_stages_ok();
            stages.retain(|s| s.stage != failing_stage);
            let state = cutover(&stages, &[], true);
            assert_eq!(state.failing(), [condition], "{failing_stage:?}");
        }
        assert_eq!(cutover(&[], &[], true).failing().len(), 8);
        assert_eq!(
            cutover(&all_stages_ok(), &[], false).failing(),
            ["version_ga"]
        );
    }

    #[test]
    fn cutover_conditions_do_not_include_the_cleanup_attestation() {
        let green = cutover(&all_stages_ok(), &[], true);
        assert!(green.all_green(), "{:?}", green.failing());
        assert!(
            green
                .items()
                .iter()
                .all(|(name, _)| *name != "cleanup_attested")
        );
    }

    #[test]
    fn post_cutover_check_blocks_without_a_complete_cleanup_attestation() {
        assert!(check_cleanup_attestation(ATTESTED).is_ok());
        assert!(check_cleanup_attestation("").is_err());
        assert!(check_cleanup_attestation("expected = []\n").is_err());
        let err = post_cutover_check(&workspace_root())
            .unwrap_err()
            .to_string();
        assert!(err.contains("no environment has been attested"), "{err}");
        let root = dist_dir("release_post_cutover_check").unwrap();
        assert!(post_cutover_check(&root).is_err(), "no attestation file");
        std::fs::create_dir_all(root.join("docs/release")).unwrap();
        std::fs::write(root.join("docs/release/cleanup-attestation.toml"), ATTESTED).unwrap();
        post_cutover_check(&root).unwrap();
    }

    #[test]
    fn a_cleanup_attestation_with_a_gap_a_leftover_or_a_blank_field_is_refused() {
        for (needle, replacement, expected) in [
            (
                "expected = [\"production\"]",
                "expected = [\"production\", \"staging\"]",
                "staging",
            ),
            ("python_images = 0", "python_images = 1", "still has Python"),
            ("checked_by = \"lead\"", "checked_by = \" \"", "blank"),
            (
                "checked_at = \"2026-12-20\"",
                "checked_at = \"soon\"",
                "unreadable date",
            ),
            (
                "python_ops_scripts = 0",
                "python_ops_scripts = 0\nextra = 1",
                "extra",
            ),
        ] {
            let text = ATTESTED.replace(needle, replacement);
            assert_ne!(text, ATTESTED, "{needle}");
            let err = check_cleanup_attestation(&text).unwrap_err().to_string();
            assert!(err.contains(expected), "{needle}: {err}");
        }
        let twice = format!(
            "{ATTESTED}\n{}",
            &ATTESTED[ATTESTED.find("[[environment]]").unwrap()..]
        );
        assert!(
            check_cleanup_attestation(&twice)
                .unwrap_err()
                .to_string()
                .contains("twice")
        );
    }

    #[test]
    fn the_workspace_version_decides_ga_by_its_major() {
        let manifest = |version: &str| format!("[workspace.package]\nversion = \"{version}\"\n");
        assert!(workspace_version_is_ga(&manifest("1.0.0")).unwrap());
        assert!(workspace_version_is_ga(&manifest("2.3.1")).unwrap());
        assert!(!workspace_version_is_ga(&manifest("0.9.4")).unwrap());
        assert!(workspace_version_is_ga("[workspace]\n").is_err());
        assert!(workspace_version_is_ga(&manifest("x.y")).is_err());
    }

    #[test]
    fn the_report_lists_every_cutover_condition_only_for_the_cutover_profile() {
        let dir = dist_dir("release_report_cutover").unwrap();
        let mut report = sample_report();
        write_report(&report, &dir).unwrap();
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
        assert!(json["cutover"].is_null());
        report.cutover = Some(cutover(&all_stages_ok(), &["A1:y".to_owned()], false));
        write_report(&report, &dir).unwrap();
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
        assert_eq!(json["cutover"].as_object().unwrap().len(), 9);
        assert_eq!(json["cutover"]["no_open_rows"], false);
        assert_eq!(json["cutover"]["version_ga"], false);
        assert!(json["cutover"].get("cleanup_attested").is_none());
        assert_eq!(json["cutover"]["gates_green"], true);
        let markdown = std::fs::read_to_string(dir.join("report.md")).unwrap();
        assert!(markdown.contains("- version_ga: FAILED"));
        assert!(!markdown.contains("cleanup_attested"));
    }
}

mod handbook_names {
    use std::collections::BTreeSet;

    use litellm_test_suite::workspace_root;

    const HANDBOOK: &str = "docs/release/oncall-handbook.md";
    const BASELINE: &str = "docs/parity/alert_baseline.toml";

    fn read(relative: &str) -> String {
        std::fs::read_to_string(workspace_root().join(relative))
            .unwrap_or_else(|err| panic!("{relative}: {err}"))
    }

    /// Every `.rs` file under `crates/` plus the schema, concatenated.
    fn code() -> String {
        let mut text = read("scripts/schema.sql");
        let mut stack = vec![workspace_root().join("crates")];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|ext| ext == "rs") {
                    text.push_str(&std::fs::read_to_string(&path).unwrap());
                }
            }
        }
        text
    }

    fn words(text: &str, accept: impl Fn(char) -> bool) -> BTreeSet<String> {
        text.split(|c: char| !accept(c))
            .filter(|word| !word.is_empty())
            .map(str::to_owned)
            .collect()
    }

    fn metric_names(text: &str) -> BTreeSet<String> {
        words(text, |c| {
            c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'
        })
        .into_iter()
        .filter(|word| word.starts_with("litellm_") && word.len() > "litellm_".len())
        .collect()
    }

    fn routes(text: &str) -> BTreeSet<String> {
        let mut found = BTreeSet::new();
        for prefix in ["/health/", "/admin/v1/"] {
            for (at, _) in text.match_indices(prefix) {
                let route: String = text[at..]
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || "/_{}-".contains(*c))
                    .collect();
                found.insert(route);
            }
        }
        found
    }

    fn dotted_keys(text: &str) -> BTreeSet<String> {
        text.split('`')
            .skip(1)
            .step_by(2)
            .filter(|token| {
                token.contains('.')
                    && !token.contains('/')
                    && token
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c == '_' || c == '.')
            })
            .map(str::to_owned)
            .collect()
    }

    fn has_word(code: &str, word: &str) -> bool {
        code.match_indices(word).any(|(at, _)| {
            let before = code[..at].chars().next_back();
            let after = code[at + word.len()..].chars().next();
            let edge = |c: Option<char>| !c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
            edge(before) && edge(after)
        })
    }

    #[test]
    fn handbook_names_exist_in_the_code() {
        let code = code();
        let handbook = read(HANDBOOK);
        let baseline = read(BASELINE);
        let mut missing = Vec::new();
        for name in metric_names(&handbook).union(&metric_names(&baseline)) {
            if !code.contains(&format!("\"{name}\"")) {
                missing.push(format!("metric {name}"));
            }
        }
        for route in routes(&handbook) {
            if !code.contains(&format!("\"{route}")) {
                missing.push(format!("route {route}"));
            }
        }
        for key in dotted_keys(&handbook) {
            if !key.split('.').all(|segment| has_word(&code, segment)) {
                missing.push(format!("configuration key {key}"));
            }
        }
        for name in [
            "bootstrap_config",
            "price_backfill",
            "audit_log",
            "billing_resolutions",
        ] {
            if !has_word(&code, name) {
                missing.push(format!("name {name}"));
            }
        }
        assert!(
            missing.is_empty(),
            "the handbook names things the code does not have: {missing:?}"
        );
    }

    #[test]
    fn the_name_extractors_find_metrics_routes_and_keys() {
        let sample = "see `litellm_a_b` and `GET /admin/v1/x/{id}/y?state=1`, `billing.lease_ttl`, /health/ready.";
        assert_eq!(
            metric_names(sample).into_iter().collect::<Vec<_>>(),
            ["litellm_a_b"]
        );
        assert_eq!(
            routes(sample).into_iter().collect::<Vec<_>>(),
            ["/admin/v1/x/{id}/y", "/health/ready"]
        );
        assert_eq!(
            dotted_keys(sample).into_iter().collect::<Vec<_>>(),
            ["billing.lease_ttl"]
        );
        assert!(has_word("a lease_ttl b", "lease_ttl"));
        assert!(!has_word("a my_lease_ttl_x b", "lease_ttl"));
    }
}

fn debt(test: &str, waived_by: &str) -> LiveDebt {
    LiveDebt {
        test: test.to_owned(),
        group: "G9".to_owned(),
        owner: "owner".to_owned(),
        reason: "no Keycloak here".to_owned(),
        waived_by: waived_by.to_owned(),
    }
}

fn artifact_with(test: &str, ok: bool, skipped: bool, tip_valid: bool) -> RunArtifact {
    let outcome = if ok {
        TestOutcome::Ok
    } else {
        TestOutcome::Failed
    };
    RunArtifact {
        run: Run {
            listed: [test.to_owned()].into(),
            outcomes: [(test.to_owned(), outcome)].into(),
            skipped: skipped
                .then(|| SkipRow {
                    test: test.to_owned(),
                    reason: "missing: LITELLM_TEST_KEYCLOAK_URL".to_owned(),
                })
                .into_iter()
                .collect(),
        },
        started_at: Timestamp::from_second(1_800_000_000).unwrap(),
        source_tip: "tip".to_owned(),
        tip_valid,
    }
}

fn context(root: PathBuf, profile: Profile) -> Context {
    Context {
        root,
        profile,
        out: PathBuf::from("dist/release"),
        runs: Vec::new(),
        rc_report: None,
        images: Vec::new(),
    }
}

#[test]
fn every_live_debt_test_id_must_be_ok_in_a_valid_run() {
    let debts = [debt("a::one", "")];
    let paid = live_debts_findings(
        &debts,
        &[artifact_with("a::one", true, false, true)],
        &[],
        Profile::Cutover,
    );
    assert!(paid.is_empty(), "{paid:?}");
    for (label, run) in [
        ("skipped", artifact_with("a::one", true, true, true)),
        ("failed", artifact_with("a::one", false, false, true)),
        ("invalid tip", artifact_with("a::one", true, false, false)),
    ] {
        let found = live_debts_findings(&debts, &[run], &[], Profile::Cutover);
        assert_eq!(found.len(), 1, "{label}");
        assert_eq!(found[0].rule, ParityRule::R3TestNotPassed, "{label}");
    }
}

#[test]
fn live_debt_ids_must_exist_in_the_test_list() {
    let found = live_debts_findings(
        &[debt("a::typo", "")],
        &[artifact_with("a::one", true, false, true)],
        &[],
        Profile::Cutover,
    );
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].rule, ParityRule::R3EvidenceMissing);
}

/// One run that lists `listed`, all ok, with one skip row `(id, reason)`.
fn artifact_with_skip(listed: &[&str], id: &str, reason: &str) -> RunArtifact {
    RunArtifact {
        run: Run {
            listed: listed.iter().map(|test| (*test).to_owned()).collect(),
            outcomes: listed
                .iter()
                .map(|test| ((*test).to_owned(), TestOutcome::Ok))
                .collect(),
            skipped: vec![SkipRow {
                test: id.to_owned(),
                reason: reason.to_owned(),
            }],
        },
        started_at: Timestamp::from_second(1_800_000_000).unwrap(),
        source_tip: "tip".to_owned(),
        tip_valid: true,
    }
}

#[test]
fn a_skip_row_under_an_id_that_is_not_the_libtest_id_is_a_blocking_finding() {
    const TEST: &str = "infra_redis::client::cluster_keys_with_same_tag_land_in_one_slot";
    let debts = [debt(TEST, "")];
    let runs = [artifact_with_skip(
        &[TEST],
        "infra_redis::cluster_keys_with_same_tag_land_in_one_slot",
        "missing: LITELLM_TEST_REDIS_CLUSTER_URLS",
    )];
    for profile in [Profile::Rc, Profile::Cutover] {
        assert!(live_debts_findings(&debts, &runs, &[], profile).is_empty());
    }
    let found = live_skip_findings(&debts, &runs);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].rule, ParityRule::R5Orphan);
    assert!(found[0].blocking);
    assert!(
        found[0]
            .detail
            .contains("`infra_redis::cluster_keys_with_same_tag_land_in_one_slot`"),
        "{}",
        found[0].detail
    );
}

#[test]
fn an_opportunistic_or_replay_skip_under_an_unlisted_id_is_a_blocking_finding() {
    for reason in [
        OPPORTUNISTIC_REASON.to_owned(),
        format!("{REPLAY_SAMPLE_REASON_PREFIX}s: replay/openai/chat/stream"),
    ] {
        let runs = [artifact_with_skip(&["a::one"], "one", &reason)];
        let found = live_skip_findings(&[], &runs);
        assert_eq!(found.len(), 1, "{reason}: {found:?}");
        assert!(found[0].blocking, "{reason}");
    }
}

#[test]
fn a_live_skip_of_a_listed_test_without_a_debt_is_a_blocking_finding() {
    let runs = [artifact_with_skip(
        &["a::one", "a::two"],
        "a::two",
        "missing: LITELLM_TEST_KEYCLOAK_URL",
    )];
    let found = live_skip_findings(&[debt("a::one", "")], &runs);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].rule, ParityRule::R5Orphan);
    assert!(found[0].blocking);
    assert!(
        found[0].detail.contains("matches no debt"),
        "{}",
        found[0].detail
    );
    assert!(live_skip_findings(&[debt("a::two", "")], &runs).is_empty());
}

#[test]
fn opportunistic_and_replay_sample_skips_of_listed_tests_need_no_debt() {
    for reason in [
        OPPORTUNISTIC_REASON.to_owned(),
        format!("{REPLAY_SAMPLE_REASON_PREFIX}s: replay/openai/chat/stream"),
        format!("{REPLAY_SAMPLE_REASON_PREFIX}: replay/bridges/b6/thinking_to_reasoning"),
    ] {
        let runs = [artifact_with_skip(&["a::one"], "a::one", &reason)];
        let found = live_skip_findings(&[], &runs);
        assert!(found.is_empty(), "{reason}: {found:?}");
    }
}

#[test]
fn a_waived_debt_needs_a_matching_waiver_record() {
    let runs = [artifact_with("a::one", true, true, true)];
    let waiver = Waiver {
        row: "live-debt-a-one".to_owned(),
        reason: "not applicable by design".to_owned(),
        proposer: "alice".to_owned(),
        approver: "bob".to_owned(),
        anchor: "a".to_owned(),
    };
    let with_record = live_debts_findings(
        &[debt("a::one", "live-debt-a-one")],
        &runs,
        std::slice::from_ref(&waiver),
        Profile::Cutover,
    );
    assert!(with_record.is_empty(), "{with_record:?}");
    let without_record = live_debts_findings(
        &[debt("a::one", "live-debt-a-one")],
        &runs,
        &[],
        Profile::Cutover,
    );
    assert_eq!(without_record.len(), 1);
    assert_eq!(without_record[0].rule, ParityRule::R4NoWaiver);
}

#[test]
fn live_debt_stage_is_blocking_in_cutover_and_reporting_in_rc() {
    let debts = [debt("a::one", "")];
    let runs = [artifact_with("a::one", true, true, true)];
    let cutover = live_debts_findings(&debts, &runs, &[], Profile::Cutover);
    let rc = live_debts_findings(&debts, &runs, &[], Profile::Rc);
    assert_eq!(cutover.len(), 1);
    assert_eq!(rc.len(), 1);
    assert!(cutover[0].blocking);
    assert!(!rc[0].blocking);
}

#[test]
fn live_debt_stage_with_an_empty_current_run_reports_every_debt_and_blocks_only_in_cutover() {
    let root = workspace_root();
    let total = load_live_debts(&root).unwrap().len();
    for (profile, ok) in [(Profile::Rc, true), (Profile::Cutover, false)] {
        let run_dir = fresh_run_dir("release_live_debts_fresh_run");
        let outcome = live_debts_stage(
            &context(root.clone(), profile),
            &run_dir,
            Timestamp::now(),
            "HEAD",
        );
        assert_eq!(outcome.stage, Stage::LiveDebts);
        assert_eq!(outcome.ok, ok, "{profile:?}");
        assert_eq!(
            outcome.detail,
            format!("{total} debts, {total} unpaid, 0 unaccounted skips")
        );
    }
}

#[test]
fn live_debt_file_refuses_duplicate_blank_and_unknown_entries() {
    const TAIL: &str = "owner = \"o\"\nreason = \"r\"\n";
    let one = format!("[[debt]]\ntest = \"a::one\"\ngroup = \"G1\"\n{TAIL}");
    assert_eq!(parse_live_debts(&one).unwrap().len(), 1);
    assert!(parse_live_debts(&format!("{one}{one}")).is_err());
    assert!(parse_live_debts(&format!("[[debt]]\ntest = \" \"\ngroup = \"G1\"\n{TAIL}")).is_err());
    assert!(parse_live_debts(&format!("{one}extra = 1\n")).is_err());
}

#[test]
fn live_debt_without_an_owner_or_a_reason_is_refused() {
    let head = "[[debt]]\ntest = \"a::one\"\ngroup = \"G1\"\n";
    assert!(parse_live_debts(&format!("{head}reason = \"r\"\n")).is_err());
    assert!(parse_live_debts(&format!("{head}owner = \"o\"\n")).is_err());
    assert!(parse_live_debts(&format!("{head}owner = \" \"\nreason = \"r\"\n")).is_err());
    assert!(parse_live_debts(&format!("{head}owner = \"o\"\nreason = \"\"\n")).is_err());
}

#[test]
fn committed_live_debts_are_transcribed_from_the_register() {
    let root = workspace_root();
    let debts = load_live_debts(&root).unwrap();
    assert_eq!(debts.len(), 227);
    let register =
        std::fs::read_to_string(root.join("docs/superpowers/live-acceptance-register.md")).unwrap();
    let missing: Vec<&str> = debts
        .iter()
        .filter(|debt| {
            let (module, name) = debt.test.rsplit_once("::").unwrap();
            let last_module = module.rsplit("::").next().unwrap();
            !register.contains(&debt.test)
                && !(register.contains(name) && register.contains(last_module))
        })
        .map(|debt| debt.test.as_str())
        .collect();
    assert!(missing.is_empty(), "not in the register: {missing:?}");
    let waivers = std::fs::read_to_string(root.join("docs/parity/waivers.toml")).unwrap();
    let unknown_waivers: Vec<&str> = debts
        .iter()
        .filter(|debt| {
            !debt.waived_by.is_empty()
                && !waivers.contains(&format!("row = \"{}\"", debt.waived_by))
        })
        .map(|debt| debt.test.as_str())
        .collect();
    assert!(
        unknown_waivers.is_empty(),
        "waived by a row that is not in waivers.toml: {unknown_waivers:?}"
    );
    for debt in &debts {
        assert_names_a_test_of_the_suite(&root, &debt.test);
    }
}

/// Asserts that `id` (a test path below the suite root, as libtest lists it) names a test function:
/// the longest module prefix that has a file under `tests/test_suite/suite` holds `fn <name>(`. A
/// shorter prefix covers cases inside an inline `mod` of that file.
fn assert_names_a_test_of_the_suite(root: &Path, id: &str) {
    let (module, name) = id.rsplit_once("::").unwrap();
    let suite = root.join("tests/test_suite/suite");
    let segments: Vec<&str> = module.split("::").collect();
    let file = (1..=segments.len())
        .rev()
        .flat_map(|len| {
            let dir = segments[..len].join("/");
            [
                suite.join(format!("{dir}.rs")),
                suite.join(format!("{dir}/mod.rs")),
            ]
        })
        .find(|path| path.is_file())
        .unwrap_or_else(|| panic!("{id}: no module file under {}", suite.display()));
    let source = std::fs::read_to_string(&file).unwrap();
    let lines: Vec<&str> = source.lines().map(str::trim).collect();
    let macro_case = lines
        .windows(2)
        .any(|pair| pair[0].ends_with("!(") && pair[1] == format!("{name},"));
    assert!(
        source.contains(&format!("fn {name}(")) || macro_case,
        "{id} names no test of {}",
        file.display()
    );
}

const REQUIRED_DRILLS: &str = "cases = [\"e2e::drills::one\", \"e2e::drills::two\"]\n";

fn drill_record(tip: &str, cases: &[(&str, &str)]) -> String {
    let mut text =
        format!("source_tip = \"{tip}\"\nenvironment = \"staging\"\ndate = \"2026-12-10\"\n");
    for (case, artifact) in cases {
        text.push_str(&format!(
            "\n[[drills]]\ncase = \"{case}\"\nartifact = \"{artifact}\"\n"
        ));
    }
    text
}

#[test]
fn drill_records_cover_the_required_cases_on_a_valid_source_tip() {
    let dir = repo("release_drill_records_valid");
    let tip = commit(&dir, "crates/a/src/lib.rs", "one");
    commit(&dir, "docs/parity/required_drills.toml", REQUIRED_DRILLS);
    commit(&dir, "docs/release/drills/2026-12-10/one.txt", "timeline");
    commit(&dir, "docs/release/drills/2026-12-10/two.txt", "timeline");
    let head = commit(
        &dir,
        "docs/release/drills/2026-12-10.toml",
        &drill_record(
            &tip,
            &[
                ("e2e::drills::one", "docs/release/drills/2026-12-10/one.txt"),
                ("e2e::drills::two", "docs/release/drills/2026-12-10/two.txt"),
            ],
        ),
    );
    let coverage = check_drill_records(&dir, &head).unwrap();
    assert_eq!(coverage.records, 1);
    assert_eq!(coverage.stale_records, 0);
    assert!(coverage.missing.is_empty(), "{coverage:?}");
}

#[test]
fn a_drill_record_on_a_stale_source_tip_covers_nothing() {
    let dir = repo("release_drill_records_stale");
    let tip = commit(&dir, "crates/a/src/lib.rs", "one");
    commit(&dir, "docs/parity/required_drills.toml", REQUIRED_DRILLS);
    commit(&dir, "docs/release/drills/2026-12-10/one.txt", "timeline");
    commit(
        &dir,
        "docs/release/drills/2026-12-10.toml",
        &drill_record(
            &tip,
            &[("e2e::drills::one", "docs/release/drills/2026-12-10/one.txt")],
        ),
    );
    let head = commit(&dir, "crates/a/src/lib.rs", "two");
    let coverage = check_drill_records(&dir, &head).unwrap();
    assert_eq!(coverage.stale_records, 1);
    assert_eq!(coverage.missing, ["e2e::drills::one", "e2e::drills::two"]);
}

#[test]
fn a_drill_record_missing_a_required_case_lists_it() {
    let dir = repo("release_drill_records_partial");
    let tip = commit(&dir, "crates/a/src/lib.rs", "one");
    commit(&dir, "docs/parity/required_drills.toml", REQUIRED_DRILLS);
    commit(&dir, "docs/release/drills/2026-12-10/one.txt", "timeline");
    let head = commit(
        &dir,
        "docs/release/drills/2026-12-10.toml",
        &drill_record(
            &tip,
            &[("e2e::drills::one", "docs/release/drills/2026-12-10/one.txt")],
        ),
    );
    assert_eq!(
        check_drill_records(&dir, &head).unwrap().missing,
        ["e2e::drills::two"]
    );
}

#[test]
fn malformed_drill_records_are_refused() {
    let cases: [(&str, String); 4] = [
        (
            "artifact_absent",
            drill_record("t", &[("e2e::drills::one", "docs/release/drills/none.txt")]),
        ),
        (
            "artifact_outside",
            drill_record("t", &[("e2e::drills::one", "../outside.txt")]),
        ),
        ("no_drill", drill_record("t", &[])),
        (
            "unknown_key",
            format!("{}extra = 1\n", drill_record("t", &[])),
        ),
    ];
    for (label, text) in cases {
        let dir = repo(&format!("release_drill_records_bad_{label}"));
        commit(&dir, "crates/a/src/lib.rs", "one");
        commit(&dir, "docs/parity/required_drills.toml", REQUIRED_DRILLS);
        let head = commit(&dir, "docs/release/drills/2026-12-10.toml", &text);
        assert!(check_drill_records(&dir, &head).is_err(), "{label}");
    }
    let dir = repo("release_drill_records_bad_name");
    let tip = commit(&dir, "crates/a/src/lib.rs", "one");
    commit(&dir, "docs/parity/required_drills.toml", REQUIRED_DRILLS);
    commit(&dir, "docs/release/drills/a.txt", "x");
    let head = commit(
        &dir,
        "docs/release/drills/2026-12-11.toml",
        &drill_record(&tip, &[("e2e::drills::one", "docs/release/drills/a.txt")]),
    );
    assert!(check_drill_records(&dir, &head).is_err());
}

#[test]
fn drill_stage_blocks_missing_coverage_in_cutover_and_reports_it_in_rc() {
    let dir = repo("release_drill_stage_profiles");
    commit(&dir, "crates/a/src/lib.rs", "one");
    let head = commit(&dir, "docs/parity/required_drills.toml", REQUIRED_DRILLS);
    for (profile, ok) in [(Profile::Rc, true), (Profile::Cutover, false)] {
        let outcome = drill_records_stage(&context(dir.clone(), profile), &head);
        assert_eq!(outcome.stage, Stage::DrillRecords);
        assert_eq!(outcome.ok, ok, "{profile:?}");
        assert!(
            outcome.detail.contains("e2e::drills::two"),
            "{}",
            outcome.detail
        );
    }
}

#[test]
fn drill_stage_fails_in_every_profile_when_a_record_is_malformed() {
    let dir = repo("release_drill_stage_malformed");
    commit(&dir, "crates/a/src/lib.rs", "one");
    commit(&dir, "docs/parity/required_drills.toml", REQUIRED_DRILLS);
    let head = commit(&dir, "docs/release/drills/2026-12-10.toml", "not toml [");
    assert!(!drill_records_stage(&context(dir, Profile::Rc), &head).ok);
}

#[test]
fn committed_required_drills_name_cases_of_the_drill_runbook() {
    let root = workspace_root();
    let required = std::fs::read_to_string(root.join("docs/parity/required_drills.toml")).unwrap();
    let runbook = std::fs::read_to_string(root.join("docs/release/dr-drills.md")).unwrap();
    let cases: Vec<&str> = required
        .lines()
        .filter_map(|line| line.trim().strip_prefix('"'))
        .filter_map(|rest| rest.split('"').next())
        .collect();
    assert!(!cases.is_empty());
    for case in cases {
        assert!(case.starts_with("e2e::drills::"), "{case}");
        assert!(runbook.contains(case), "{case} is not in dr-drills.md");
        assert_names_a_test_of_the_suite(&root, case);
    }
}

/// A run directory as the strict run leaves it: libtest files and no `report.json`.
fn fresh_run_dir(case: &str) -> PathBuf {
    let dir = dist_dir(case).unwrap();
    for entry in std::fs::read_dir(&dir).unwrap().flatten() {
        std::fs::remove_file(entry.path()).ok();
    }
    std::fs::write(dir.join("list.txt"), "").unwrap();
    std::fs::write(dir.join("run.txt"), "").unwrap();
    dir
}

#[test]
fn parity_stage_reads_the_current_run_without_its_report_file() {
    let root = workspace_root();
    let head = git(&root, &["rev-parse", "HEAD"]);
    let run_dir = fresh_run_dir("release_parity_fresh_run");
    assert!(!run_dir.join("report.json").exists());
    let (outcome, _) = parity_stage(
        &context(root, Profile::Rc),
        &run_dir,
        Timestamp::now(),
        &head,
    );
    assert_eq!(outcome.stage, Stage::Parity);
    assert!(
        !outcome.detail.contains("report.json"),
        "the stage looked for the report of the run in progress: {}",
        outcome.detail
    );
}
