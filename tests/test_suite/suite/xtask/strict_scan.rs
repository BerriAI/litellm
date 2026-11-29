use std::path::PathBuf;

use ::xtask::strict_scan::{ENV_ALLOWLIST, ScanRule, scan};
use litellm_test_suite::{dist_dir, workspace_root};

const IGNORE: &str = concat!("#[", "ignore");
const ENV_VAR: &str = concat!("std::env::", "var(\"X\")");
const ENV_VAR_OS: &str = concat!("std::env::", "var_os(NAME)");
const SKIP_FILE: &str = concat!("skipped", ".tsv");

fn fixture(case: &str, files: &[(&str, String)]) -> PathBuf {
    let root = dist_dir(case).unwrap();
    for entry in ["tests", "xtask"] {
        std::fs::remove_dir_all(root.join(entry)).ok();
    }
    for (rel, body) in files {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, body).unwrap();
    }
    root
}

fn rules(root: &PathBuf) -> Vec<(String, usize, ScanRule)> {
    scan(root)
        .unwrap()
        .into_iter()
        .map(|v| {
            let rel = v
                .path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .into_owned();
            (rel, v.line, v.rule)
        })
        .collect()
}

#[test]
fn ignore_attribute_is_rejected() {
    let root = fixture(
        "strict_scan_ignore",
        &[(
            "xtask/src/a.rs",
            format!("fn ok() {{}}\n{IGNORE}]\n#[test]\nfn t() {{}}\n"),
        )],
    );
    assert_eq!(
        rules(&root),
        [("xtask/src/a.rs".to_owned(), 2, ScanRule::IgnoreAttribute)]
    );
}

#[test]
fn ignore_attribute_in_a_trailing_comment_is_rejected() {
    let root = fixture(
        "strict_scan_ignore_comment",
        &[(
            "tests/test_suite/suite/a.rs",
            format!("fn ok() {{}} // {IGNORE}]\n"),
        )],
    );
    assert_eq!(rules(&root).len(), 1);
}

#[test]
fn env_reads_through_a_constant_are_rejected_outside_the_allowlist() {
    let root = fixture(
        "strict_scan_env",
        &[(
            "tests/test_suite/suite/a.rs",
            format!(
                "const V: &str = \"X\";\nfn f() {{ let _ = {ENV_VAR}; let _ = {ENV_VAR_OS}; }}\n"
            ),
        )],
    );
    assert_eq!(
        rules(&root),
        [(
            "tests/test_suite/suite/a.rs".to_owned(),
            2,
            ScanRule::DirectEnvRead
        )]
    );
}

#[test]
fn allowlisted_files_may_read_the_env() {
    let (allowed, reason) = ENV_ALLOWLIST[0];
    assert!(!reason.is_empty());
    let root = fixture(
        "strict_scan_env_allowed",
        &[(allowed, format!("fn f() {{ let _ = {ENV_VAR}; }}\n"))],
    );
    assert!(rules(&root).is_empty());
}

#[test]
fn every_allowlist_entry_names_a_reason() {
    assert!(
        ENV_ALLOWLIST
            .iter()
            .all(|(path, reason)| !path.is_empty() && !reason.trim().is_empty())
    );
}

#[test]
fn skipped_tsv_literal_outside_the_gate_module_is_rejected_but_prose_is_not() {
    let root = fixture(
        "strict_scan_skip_file",
        &[
            (
                "tests/test_suite/suite/a.rs",
                format!(
                    "/// recorded in `{SKIP_FILE}`\nfn f() {{ let _ = dir.join(\"{SKIP_FILE}\"); }}\n"
                ),
            ),
            (
                "tests/test_suite/src/live.rs",
                format!("fn g() {{ let _ = dir.join(\"{SKIP_FILE}\"); }}\n"),
            ),
        ],
    );
    assert_eq!(
        rules(&root),
        [(
            "tests/test_suite/suite/a.rs".to_owned(),
            2,
            ScanRule::DirectSkipFileWrite
        )]
    );
}

#[test]
fn a_gated_test_without_a_gate_call_is_rejected() {
    let body = "#[tokio::test]\nasync fn fetch_live() {\n    if missing() {\n        return;\n    }\n}\n\n#[test]\nfn gated_live() {\n    let _ = live::require(\"x\", &[]);\n}\n\n#[test]\nfn local_only() {}\n\nmod live {\n    #[test]\n    fn inside_the_module() {\n        let value = { 1 };\n        let _ = value;\n    }\n}\n";
    let root = fixture(
        "strict_scan_gate",
        &[("tests/test_suite/suite/a.rs", body.to_owned())],
    );
    assert_eq!(
        rules(&root),
        [
            (
                "tests/test_suite/suite/a.rs".to_owned(),
                2,
                ScanRule::LiveTestWithoutGate
            ),
            (
                "tests/test_suite/suite/a.rs".to_owned(),
                18,
                ScanRule::LiveTestWithoutGate
            ),
        ]
    );
}

#[test]
fn only_the_live_suffix_and_the_live_module_need_a_gate_and_helpers_named_live_count() {
    let body = "#[test]\nfn team_liveness_is_rechecked() {}\n\n#[test]\nfn chat_live() {\n    live_chat(\"x\");\n}\n\n#[test]\nfn vertex_live_route_maps_to_the_adapter() {}\n";
    let root = fixture(
        "strict_scan_suffix",
        &[("tests/test_suite/suite/a.rs", body.to_owned())],
    );
    assert!(rules(&root).is_empty());
}

#[test]
fn braces_inside_strings_and_comments_do_not_end_a_function_body() {
    let body = "#[test]\nfn text_live() {\n    let s = \"}\";\n    // }\n    let c = '}';\n    live::require(\"x\", &[]).unwrap();\n}\n";
    let root = fixture(
        "strict_scan_braces",
        &[("tests/test_suite/suite/a.rs", body.to_owned())],
    );
    assert!(rules(&root).is_empty());
}

#[test]
fn the_real_repository_has_zero_violations() {
    let violations = scan(&workspace_root()).unwrap();
    assert!(violations.is_empty(), "{violations:#?}");
}
