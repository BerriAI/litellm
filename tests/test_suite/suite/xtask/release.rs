use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

use ::xtask::parity::gate::{Evaluation, ParityRule, Profile, RunArtifact, evaluate};
use ::xtask::parity::ledger::{Approvers, Ledger};
use ::xtask::parity::ratchet::load_rc_report;
use ::xtask::parity::results::{Run, SkipRow, TestOutcome};
use ::xtask::parity::rows::{Row, RowId, RowStatus};
use ::xtask::release::{
    CARGO_STATIC, Context, OPPORTUNISTIC_REASON, Report, SKIPPED_FILE, Stage, StageResult,
    TEST_MODE_VARIABLE, Totals, XTASK_STATIC, check_skipped, check_test_args, child_command,
    interpreter_violation, path_has_python, plan, preconditions, remove_stale_skipped,
    sdk_lock_versions, write_report,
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
