use std::path::PathBuf;

use ::xtask::strict_scan::{
    CRATE_ENV_READS, ENV_ALLOWLIST, REFUSAL_REASON_ALLOWLIST, ScanRule, scan,
};
use litellm_test_suite::{dist_dir, workspace_root};

const IGNORE: &str = concat!("#[", "ignore");
const ENV_VAR: &str = concat!("std::env::", "var(\"X\")");
const ENV_VAR_OS: &str = concat!("std::env::", "var_os(NAME)");
const ENV_VARS: &str = concat!("std::env::", "vars()");
const ENV_VARS_OS: &str = concat!("std::env::", "vars_os()");
const SKIP_FILE: &str = concat!("skipped", ".tsv");
const QUERY: &str = concat!("sqlx::query", "!(");
const QUERY_AS: &str = concat!("sqlx::query_as", "!(");
const QUERY_SCALAR: &str = concat!("sqlx::query_scalar", "!(");

fn fixture(case: &str, files: &[(&str, String)]) -> PathBuf {
    let root = dist_dir(case).unwrap();
    for entry in ["crates", "tests", "xtask"] {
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
fn star_projections_in_sqlx_macro_text_are_rejected_and_other_stars_are_not() {
    let crate_body = format!(
        r##"fn a() {{
    {QUERY}r#"WITH g AS (SELECT 1 AS n)
       SELECT * FROM g"#);
    {QUERY_AS}Row, "SELECT DISTINCT t.* FROM t");
    {QUERY_SCALAR}"DELETE FROM t RETURNING *");
    {QUERY}"SELECT count(*), sum(a * b), f(t.*) FROM t WHERE x = '*' -- , *");
    {QUERY}"SELECT a, * FROM t");
    let prose = "SELECT * FROM t";
}}
"##
    );
    let root = fixture(
        "strict_scan_select_star",
        &[
            ("crates/x/src/a.rs", crate_body),
            (
                "tests/test_suite/suite/a.rs",
                format!("fn t() {{ {QUERY}\"SELECT * FROM t\"); }}\n"),
            ),
        ],
    );
    let star = |rel: &str, line| (rel.to_owned(), line, ScanRule::SelectStar);
    assert_eq!(
        rules(&root),
        [
            star("tests/test_suite/suite/a.rs", 1),
            star("crates/x/src/a.rs", 3),
            star("crates/x/src/a.rs", 4),
            star("crates/x/src/a.rs", 5),
            star("crates/x/src/a.rs", 7),
        ]
    );
}

#[test]
fn crates_are_scanned_only_for_star_projections_env_reads_and_refusal_reasons() {
    let root = fixture(
        "strict_scan_select_star_only",
        &[(
            "crates/x/src/a.rs",
            format!("{IGNORE}]\nfn f() {{ let _ = {ENV_VAR}; }}\n"),
        )],
    );
    assert_eq!(
        rules(&root),
        [("crates/x/src/a.rs".to_owned(), 2, ScanRule::DirectEnvRead)]
    );
}

#[test]
fn whole_environment_reads_are_rejected_outside_the_allowlist() {
    let root = fixture(
        "strict_scan_env_vars",
        &[(
            "tests/test_suite/suite/a.rs",
            format!("fn f() {{\n    let _ = {ENV_VARS};\n    let _ = {ENV_VARS_OS};\n}}\n"),
        )],
    );
    let read = |line| {
        (
            "tests/test_suite/suite/a.rs".to_owned(),
            line,
            ScanRule::DirectEnvRead,
        )
    };
    assert_eq!(rules(&root), [read(2), read(3)]);
}

#[test]
fn a_listed_crate_file_may_read_the_env_up_to_its_count_and_one_more_read_rejects_every_read() {
    let (listed, reads, _) = CRATE_ENV_READS[0];
    let body = |count: usize| {
        (0..count)
            .map(|index| format!("fn f{index}() {{ let _ = {ENV_VAR_OS}; }}\n"))
            .collect::<String>()
    };
    let root = fixture("strict_scan_crate_env_listed", &[(listed, body(reads))]);
    assert!(rules(&root).is_empty());

    let root = fixture("strict_scan_crate_env_extra", &[(listed, body(reads + 1))]);
    let flagged = rules(&root);
    assert_eq!(flagged.len(), reads + 1, "{flagged:?}");
    assert!(
        flagged
            .iter()
            .all(|(rel, _, rule)| rel == listed && *rule == ScanRule::DirectEnvRead),
        "{flagged:?}"
    );
}

#[test]
fn every_crate_env_read_entry_is_under_crates_with_a_count_and_a_reason() {
    assert!(CRATE_ENV_READS.iter().all(|(path, reads, reason)| {
        path.starts_with("crates/") && *reads > 0 && !reason.trim().is_empty()
    }));
}

#[test]
fn a_refusal_reason_literal_in_crates_outside_the_allowlist_is_rejected() {
    let crate_body = concat!(
        "// a \"price_missing\" refusal\n",
        "fn a() -> Unboundable { Unboundable { unit: \"cost\", reason: \"price_missing\" } }\n",
        "fn b() { fail(\"cost\", \"price_required\"); }\n",
        "fn c() { fail(\"window\", \"bound_required\"); }\n",
        "const RESERVED: &str = \"price_missing_reserved\";\n",
        "fn d() { fail(\"cost\", PRICE_MISSING); }\n",
    );
    let (allowed, _) = REFUSAL_REASON_ALLOWLIST[0];
    let root = fixture(
        "strict_scan_refusal_reason",
        &[
            ("crates/x/src/a.rs", crate_body.to_owned()),
            (
                allowed,
                "pub const PRICE_MISSING: &str = \"price_missing\";\n".to_owned(),
            ),
            (
                "tests/test_suite/suite/a.rs",
                "fn t() { assert_eq!(reason, \"price_missing\"); }\n".to_owned(),
            ),
        ],
    );
    let retyped = |line| {
        (
            "crates/x/src/a.rs".to_owned(),
            line,
            ScanRule::RetypedRefusalReason,
        )
    };
    assert_eq!(rules(&root), [retyped(2), retyped(3), retyped(4)]);
}

#[test]
fn every_refusal_reason_allowlist_entry_names_a_reason() {
    assert!(
        REFUSAL_REASON_ALLOWLIST
            .iter()
            .all(|(path, reason)| path.starts_with("crates/") && !reason.trim().is_empty())
    );
}

#[test]
fn the_real_repository_has_zero_violations() {
    let violations = scan(&workspace_root()).unwrap();
    assert!(violations.is_empty(), "{violations:#?}");
}
