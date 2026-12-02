//! The compliance rules of design §8.23.22, branch by branch. The inputs are built from the rule's
//! own branches (the reference rule file is the oracle); a golden set taken from real spend logs
//! is a recorded debt in the P9 ledger.

use litellm_domain::platform::compliance::{
    ComplianceInput, GuardrailRecord, Regulation, eu_ai_act, gdpr, ran_in_mode, ran_in_pre_call,
};
use serde_json::{Value, json};

fn record(status: &str, mode: Option<Value>) -> GuardrailRecord {
    GuardrailRecord {
        status: Some(status.to_owned()),
        mode,
    }
}

fn input(guardrails: Vec<GuardrailRecord>) -> ComplianceInput {
    ComplianceInput {
        user_id: Some("user-1".to_owned()),
        model: Some("gpt-4o".to_owned()),
        timestamp: Some("2026-12-01T10:00:00Z".to_owned()),
        guardrails,
    }
}

fn pre_call(status: &str) -> GuardrailRecord {
    record(status, Some(json!("pre_call")))
}

#[test]
fn eu_ai_act_three_checks_golden() {
    let report = eu_ai_act(&input(vec![
        pre_call("success"),
        record("success", Some(json!("post_call"))),
        record("not_run", Some(json!("pre_call"))),
    ]));
    assert_eq!(report.regulation, "EU AI Act");
    assert!(report.compliant);
    let seen: Vec<(&str, &str, bool, &str)> = report
        .checks
        .iter()
        .map(|c| (c.check_name, c.article, c.passed, c.detail.as_str()))
        .collect();
    assert_eq!(
        seen,
        [
            (
                "Guardrails applied",
                "Art. 9",
                true,
                "2 guardrail(s) applied"
            ),
            (
                "Content screened before LLM",
                "Art. 5",
                true,
                "1 pre-call guardrail(s) screened content"
            ),
            (
                "Audit record complete",
                "Art. 12",
                true,
                "All required audit fields present"
            ),
        ]
    );
}

#[test]
fn eu_ai_act_failures_carry_the_reference_details() {
    let report = eu_ai_act(&ComplianceInput {
        user_id: None,
        model: Some(String::new()),
        timestamp: None,
        guardrails: vec![record("success", Some(json!("post_call")))],
    });
    assert!(!report.compliant);
    let details: Vec<&str> = report.checks.iter().map(|c| c.detail.as_str()).collect();
    assert_eq!(
        details,
        [
            "1 guardrail(s) applied",
            "No pre-call screening applied",
            "Missing: user_id, model, timestamp"
        ]
    );
    let none = eu_ai_act(&input(Vec::new()));
    let details: Vec<&str> = none.checks.iter().map(|c| c.detail.as_str()).collect();
    assert_eq!(
        details,
        [
            "No guardrails applied",
            "No pre-call screening applied",
            "Missing: guardrail_results"
        ]
    );
}

#[test]
fn gdpr_three_checks_golden() {
    let report = gdpr(&input(vec![pre_call("guardrail_intervened")]));
    assert_eq!(report.regulation, "GDPR");
    assert!(report.compliant);
    let seen: Vec<(&str, &str, bool, &str)> = report
        .checks
        .iter()
        .map(|c| (c.check_name, c.article, c.passed, c.detail.as_str()))
        .collect();
    assert_eq!(
        seen,
        [
            (
                "Data protection applied",
                "Art. 32",
                true,
                "1 pre-call guardrail(s) protect data"
            ),
            (
                "Sensitive data protected",
                "Art. 5(1)(c)",
                true,
                "Guardrail intervened to protect sensitive data"
            ),
            (
                "Audit record complete",
                "Art. 30",
                true,
                "All required audit fields present"
            ),
        ]
    );
    let passed = gdpr(&input(vec![pre_call("success"), pre_call("success")]));
    assert_eq!(passed.checks[1].detail, "No sensitive data detected");
    assert!(passed.checks[1].passed);
}

#[test]
fn gdpr_flagged_and_failed_to_respond_are_neither_intervened_nor_passed() {
    for status in ["guardrail_flagged", "guardrail_failed_to_respond"] {
        let report = gdpr(&input(vec![pre_call(status)]));
        let check = &report.checks[1];
        assert!(!check.passed, "{status}");
        assert_eq!(
            check.detail,
            "No pre-call guardrails to protect sensitive data"
        );
        assert!(!report.compliant);
    }
    let mixed = gdpr(&input(vec![
        pre_call("success"),
        pre_call("guardrail_flagged"),
    ]));
    assert!(!mixed.checks[1].passed);
    let no_pre_call = gdpr(&input(vec![record("success", Some(json!("post_call")))]));
    assert!(!no_pre_call.checks[0].passed);
    assert_eq!(
        no_pre_call.checks[0].detail,
        "No pre-call data protection applied"
    );
    assert!(!no_pre_call.checks[1].passed);
}

#[test]
fn dead_statuses_failed_and_blocked_never_match_the_log_vocabulary_but_the_rule_keeps_them() {
    for status in ["failed", "blocked"] {
        let report = gdpr(&input(vec![pre_call(status)]));
        assert!(report.checks[1].passed, "{status}");
        assert_eq!(
            report.checks[1].detail,
            "Guardrail intervened to protect sensitive data"
        );
    }
    // The statuses the gateway's own log stores map to the log vocabulary, never to these two.
    let gateway = [
        "success",
        "guardrail_flagged",
        "guardrail_intervened",
        "guardrail_failed_to_respond",
        "not_run",
    ];
    assert!(!gateway.contains(&"failed") && !gateway.contains(&"blocked"));
}

#[test]
fn a_record_without_a_status_ran_and_passes_nothing() {
    let report = gdpr(&input(vec![GuardrailRecord {
        status: None,
        mode: None,
    }]));
    assert!(report.checks[0].passed);
    assert!(!report.checks[1].passed);
}

#[test]
fn compliant_is_the_and_of_all_checks() {
    let one_failure = gdpr(&ComplianceInput {
        user_id: None,
        ..input(vec![pre_call("success")])
    });
    assert!(one_failure.checks[0].passed && one_failure.checks[1].passed);
    assert!(!one_failure.checks[2].passed);
    assert!(!one_failure.compliant);
}

#[test]
fn mode_judgement_table_incl_default_tags_and_non_pre_call_values() {
    let pre = |mode: Option<Value>| ran_in_pre_call(mode.as_ref());
    // Absent or null: the reference treats it as pre_call.
    assert!(pre(None));
    assert!(pre(Some(Value::Null)));
    assert!(!ran_in_mode(None, "post_call"));
    // Strings.
    assert!(pre(Some(json!("pre_call"))));
    assert!(!pre(Some(json!("post_call"))));
    // Lists: non-empty and every entry equal.
    assert!(pre(Some(json!(["pre_call", "pre_call"]))));
    assert!(!pre(Some(json!(["pre_call", "post_call"]))));
    assert!(!pre(Some(json!([]))));
    assert!(!pre(Some(json!([1]))));
    // {default, tags}: the default must exist and every branch must run only in the mode.
    assert!(pre(Some(json!({"default": "pre_call"}))));
    assert!(pre(Some(
        json!({"default": ["pre_call"], "tags": {"a": "pre_call", "b": ["pre_call"]}})
    )));
    assert!(!pre(Some(json!({"tags": {"a": "pre_call"}}))));
    assert!(!pre(Some(json!({"default": null}))));
    assert!(!pre(Some(
        json!({"default": "pre_call", "tags": {"a": "post_call"}})
    )));
    assert!(!pre(Some(json!({"default": "pre_call", "tags": {"a": 5}}))));
    assert!(pre(Some(
        json!({"default": "pre_call", "tags": ["not", "a", "map"]})
    )));
    // Anything else is false (conservative).
    assert!(!pre(Some(json!(5))));
    assert!(!pre(Some(json!(true))));
}

#[test]
fn regulation_names_are_the_path_segments() {
    assert_eq!(Regulation::parse("eu-ai-act"), Some(Regulation::EuAiAct));
    assert_eq!(Regulation::parse("gdpr"), Some(Regulation::Gdpr));
    assert_eq!(Regulation::parse("GDPR"), None);
    assert_eq!(Regulation::parse("hipaa"), None);
    let sample = input(vec![pre_call("success")]);
    assert_eq!(Regulation::Gdpr.check(&sample), gdpr(&sample));
    assert_eq!(Regulation::EuAiAct.check(&sample), eu_ai_act(&sample));
}
