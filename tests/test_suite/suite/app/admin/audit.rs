//! The redacted audit diff (plan P10 Task 5b, D9).

use litellm_app::admin::audit::{AuditDetails, REDACTED};
use litellm_util::redaction::SecretRedactor;
use serde_json::json;

#[test]
fn diff_redacts_secret_named_fields_at_any_depth() {
    let before =
        json!({"name": "a", "auth": {"client_secret": "old-secret", "mode": "x"}, "api_key": "k1"});
    let after =
        json!({"name": "a", "auth": {"client_secret": "new-secret", "mode": "y"}, "api_key": "k2"});
    let details = AuditDetails::diff(&before, &after, &[]);
    let text = details.to_string();
    assert!(!text.contains("old-secret") && !text.contains("new-secret"));
    assert!(!text.contains("k1") && !text.contains("k2"));
    let changes = &details["changes"];
    assert_eq!(changes["auth.client_secret"]["before"], REDACTED);
    assert_eq!(changes["auth.client_secret"]["after"], REDACTED);
    assert_eq!(changes["api_key"]["after"], REDACTED);
    // A harmless sibling is shown as it changed.
    assert_eq!(changes["auth.mode"], json!({"before": "x", "after": "y"}));
}

#[test]
fn diff_redacts_the_names_the_caller_lists_and_every_name_part() {
    let details = AuditDetails::diff(
        &json!({"webhook_url": "https://a", "ciphertext": "AA", "password_hash": "h1", "note": "n"}),
        &json!({"webhook_url": "https://b", "ciphertext": "BB", "password_hash": "h2", "note": "m"}),
        &["webhook_url"],
    );
    let changes = &details["changes"];
    for field in ["webhook_url", "ciphertext", "password_hash"] {
        assert_eq!(changes[field]["before"], REDACTED, "{field}");
    }
    assert_eq!(changes["note"]["after"], "m");
}

#[test]
fn diff_records_only_changed_fields_and_added_or_removed_ones() {
    let before = json!({"same": 1, "nested": {"keep": true, "drop": 1}, "list": [1, 2]});
    let after = json!({"same": 1, "nested": {"keep": true, "add": 2}, "list": [1, 2, 3]});
    let details = AuditDetails::diff(&before, &after, &[]);
    let changes = details["changes"].as_object().unwrap();
    let names: Vec<&str> = changes.keys().map(String::as_str).collect();
    assert_eq!(names, ["list", "nested.add", "nested.drop"]);
    assert_eq!(changes["nested.add"], json!({"before": null, "after": 2}));
    assert_eq!(changes["nested.drop"], json!({"before": 1, "after": null}));
    assert_eq!(
        AuditDetails::diff(&before, &before, &[])["changes"],
        json!({})
    );
}

#[test]
fn scrub_removes_secret_shapes_from_free_text() {
    let redactor = SecretRedactor::new(8).unwrap();
    let details =
        json!({"changes": {"note": {"after": "token sk-abcdefghijklmnopqrstuvwxyz0123456789"}}});
    let scrubbed = AuditDetails::scrub(&details, &redactor);
    assert!(!scrubbed.to_string().contains("abcdefghijklmnopqrstuvwxyz"));
}
