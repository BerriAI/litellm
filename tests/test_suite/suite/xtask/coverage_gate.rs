use ::xtask::coverage_gate::{Exception, Thresholds, check, parse_exceptions};
use ::xtask::parity::gate::ParityRule;
use litellm_test_suite::fixture_path;
use serde_json::{Value, json};

/// A summary in the shape of `cargo llvm-cov report --json --summary-only` with one entry per
/// `(path under the checkout, line count, covered lines)`.
fn summary(files: &[(&str, u64, u64)]) -> Value {
    let entries: Vec<Value> = files
        .iter()
        .map(|(path, count, covered)| {
            json!({
                "filename": format!("/work/litellm/{path}"),
                "summary": {"lines": {"count": count, "covered": covered, "percent": 0.0}},
            })
        })
        .collect();
    json!({"data": [{"files": entries}]})
}

fn failing(files: &[(&str, u64, u64)], exceptions: &[Exception]) -> usize {
    check(
        &summary(files),
        &Thresholds::design_section_11(),
        exceptions,
    )
    .unwrap()
    .len()
}

#[test]
fn domain_below_100_fails() {
    assert_eq!(failing(&[("crates/domain/src/a.rs", 100, 99)], &[]), 1);
    assert_eq!(failing(&[("crates/domain/src/a.rs", 100, 100)], &[]), 0);
    let findings = check(
        &summary(&[("crates/domain/src/a.rs", 100, 99)]),
        &Thresholds::design_section_11(),
        &[],
    )
    .unwrap();
    assert_eq!(findings[0].rule, ParityRule::R3TestNotPassed);
    assert!(findings[0].blocking);
    assert!(findings[0].detail.contains("crates/domain/src/a.rs"));
}

#[test]
fn admission_billing_router_modules_must_be_100() {
    for dir in ["admission", "billing", "router"] {
        let path = format!("crates/app/src/{dir}/x.rs");
        assert_eq!(failing(&[(&path, 100, 99)], &[]), 1, "{dir}");
        assert_eq!(failing(&[(&path, 100, 100)], &[]), 0, "{dir}");
    }
}

#[test]
fn other_app_modules_need_90() {
    assert_eq!(failing(&[("crates/app/src/other/x.rs", 100, 89)], &[]), 1);
    assert_eq!(failing(&[("crates/app/src/other/x.rs", 100, 90)], &[]), 0);
}

#[test]
fn paths_outside_the_gated_crates_are_not_judged() {
    assert_eq!(
        failing(&[("crates/infra-postgres/src/x.rs", 100, 1)], &[]),
        0
    );
}

#[test]
fn listed_exception_lines_are_subtracted_and_unlisted_ones_are_not() {
    let files = [("crates/domain/src/a.rs", 100, 98)];
    let two = Exception {
        path: "crates/domain/src/a.rs".to_owned(),
        lines: vec![10, 11],
        reason: "unreachable arm".to_owned(),
    };
    assert_eq!(failing(&files, std::slice::from_ref(&two)), 0);
    let one = Exception {
        lines: vec![10],
        ..two.clone()
    };
    assert_eq!(failing(&files, std::slice::from_ref(&one)), 1);
    let elsewhere = Exception {
        path: "crates/domain/src/b.rs".to_owned(),
        ..two
    };
    assert_eq!(failing(&files, std::slice::from_ref(&elsewhere)), 1);
}

#[test]
fn exception_without_reason_is_rejected() {
    for text in [
        "[[exception]]\npath = \"crates/domain/src/a.rs\"\nlines = [1]\nreason = \" \"\n",
        "[[exception]]\npath = \"crates/domain/src/a.rs\"\nlines = []\nreason = \"why\"\n",
        "[[exception]]\npath = \"\"\nlines = [1]\nreason = \"why\"\n",
        "[[exception]]\npath = \"crates/domain/src/a.rs\"\nlines = [1]\nreason = \"why\"\nextra = 1\n",
    ] {
        assert!(parse_exceptions(text).is_err(), "{text}");
    }
    assert_eq!(
        parse_exceptions(
            "[[exception]]\npath = \"crates/domain/src/a.rs\"\nlines = [1]\nreason = \"why\"\n"
        )
        .unwrap()
        .len(),
        1
    );
    assert!(parse_exceptions("").unwrap().is_empty());
}

#[test]
fn a_summary_without_files_is_an_error_not_a_pass() {
    assert!(check(&json!({"data": []}), &Thresholds::design_section_11(), &[]).is_err());
    assert!(
        check(
            &json!({"data": [{"files": [{"filename": "/x/crates/domain/src/a.rs"}]}]}),
            &Thresholds::design_section_11(),
            &[]
        )
        .is_err()
    );
}

#[test]
fn the_captured_llvm_cov_summary_is_readable_and_names_the_gated_paths() {
    let path = fixture_path("xtask/llvm_cov_summary.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "{}: {err}; capture it as fixtures/xtask/CAPTURE.md says",
            path.display()
        )
    });
    let captured: Value = serde_json::from_str(&text).unwrap();
    check(&captured, &Thresholds::design_section_11(), &[]).unwrap();
    let names: Vec<&str> = captured
        .pointer("/data/0/files")
        .and_then(Value::as_array)
        .unwrap()
        .iter()
        .filter_map(|file| file.get("filename").and_then(Value::as_str))
        .collect();
    for gated in [
        "/crates/domain/src/",
        "/crates/app/src/admission/",
        "/crates/app/src/billing/",
        "/crates/app/src/router/",
    ] {
        assert!(names.iter().any(|name| name.contains(gated)), "{gated}");
    }
}
