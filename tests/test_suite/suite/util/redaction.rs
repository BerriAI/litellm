use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, REDACTED, SecretRedactor};

#[rstest::rstest]
#[case::bearer("auth failed: Bearer abcdefghijklmnop", "auth failed: REDACTED")]
#[case::sk_key("key sk-abcdefghijklmnopqrstuvwxyz rejected", "key REDACTED rejected")]
#[case::short_sk_key_is_kept("sk-abc", "sk-abc")]
#[case::query_param("GET /v1?api_key=secret123&x=1", "GET /v1?REDACTED&x=1")]
#[case::dict_repr("{'api_key': 'abcdefghij'}", "{'REDACTED'}")]
#[case::url_credentials("postgres://user:pass@host/db", "postgres://REDACTED@host/db")]
#[case::case_insensitive("BEARER ABCDEFGHIJKLMNOP", "REDACTED")]
#[case::aws_key("AKIAABCDEFGHIJKLMNOP", "REDACTED")]
#[case::sas_signature("https://x.blob/a?sv=1&sig=abc%2B=", "https://x.blob/a?sv=1&REDACTED")]
#[case::password_needs_word_boundary("db_password=hunter2", "REDACTED")]
#[case::plain_text_is_kept(r#"{"message": "rejected"}"#, r#"{"message": "rejected"}"#)]
fn redacts_known_secret_shapes(#[case] input: &str, #[case] expected: &str) {
    assert_eq!(
        SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH)
            .unwrap()
            .redact(input),
        expected
    );
}

#[test]
fn sk_threshold_follows_the_minimum_custom_key_length() {
    let r = SecretRedactor::new(8).unwrap();
    assert_eq!(r.redact("sk-abcde"), REDACTED);
    assert_eq!(r.redact("sk-abcd"), "sk-abcd");
}

#[test]
fn internal_details_are_redacted_without_python_traceback_handling() {
    let r = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap();
    assert_eq!(
        r.try_redact_internal("connect 10.0.0.12 failed").unwrap(),
        "connect REDACTED failed"
    );
    assert_eq!(
        r.try_redact_internal("x\nTraceback (most recent call last):\ny")
            .unwrap(),
        "x\nTraceback (most recent call last):\ny"
    );
}

#[test]
fn structured_redaction_checks_the_key_value_rendering() {
    let r = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap();
    assert_eq!(
        r.try_redact_structured(Some("api_key"), "abcdefghij")
            .unwrap(),
        REDACTED
    );
    assert_eq!(
        r.try_redact_structured(Some("message"), "rejected")
            .unwrap(),
        "rejected"
    );
    assert_eq!(
        r.try_redact_structured(None, "Bearer abcdefghijklmnop")
            .unwrap(),
        REDACTED
    );
}
