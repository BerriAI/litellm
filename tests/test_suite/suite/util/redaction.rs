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

#[rstest::rstest]
#[case::single_quote("ab'cd")]
#[case::double_quote("ab\"cd")]
#[case::key_value_separator("x': 'y")]
#[case::newline("line1\nline2")]
fn sensitive_keys_are_redacted_whatever_the_value_holds(#[case] value: &str) {
    let r = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap();
    for key in [
        "api_key",
        "db_password",
        "aws_secret_access_key",
        "x-api-key",
    ] {
        assert_eq!(
            r.try_redact_structured(Some(key), value).unwrap(),
            REDACTED,
            "key {key}"
        );
    }
}

#[rstest::rstest]
#[case::authorization("authorization")]
#[case::authorization_cased("Authorization")]
#[case::proxy_authorization("proxy-authorization")]
#[case::proxy_authorization_underscore("Proxy_Authorization")]
#[case::api_dash("api-key")]
#[case::api_underscore("API_KEY")]
#[case::apikey("apikey")]
#[case::x_api_key("X-API-Key")]
#[case::cookie("cookie")]
#[case::set_cookie("Set-Cookie")]
#[case::set_cookie_underscore("set_cookie")]
#[case::password("password")]
#[case::passwd("passwd")]
#[case::secret("secret")]
#[case::client_secret("client_secret")]
#[case::client_secret_dash("Client-Secret")]
#[case::access_token("access_token")]
#[case::refresh_token("refresh-token")]
#[case::id_token("id_token")]
#[case::private_key("private_key")]
#[case::token("token")]
#[case::credentials("credentials")]
#[case::suffix_secret("app_secret")]
#[case::suffix_password("db-password")]
#[case::suffix_token("github_token")]
#[case::suffix_api_key("openai_api_key")]
#[case::contains_api_key("github_api_key_value")]
#[case::contains_secret("secret_value_blob")]
#[case::contains_password("password_hash_input")]
#[case::contains_passwd("passwd_file_body")]
#[case::contains_credential("gcp_credential_json")]
#[case::contains_bearer("bearer_header")]
#[case::contains_access_token("access_token_value")]
#[case::contains_auth_token("x_auth_token_raw")]
#[case::suffix_key("cache_key")]
#[case::master_key("master_key")]
#[case::connection_string("connection_string")]
#[case::composite_connection_string("db_connection_string")]
#[case::database_url("database_url")]
#[case::dsn("dsn")]
#[case::webhook_url("slack_webhook_url")]
#[case::plural_access_tokens("access_tokens")]
#[case::plural_refresh_tokens("Refresh-Tokens")]
#[case::plural_id_tokens("id_tokens")]
#[case::plural_auth_tokens("x_auth_tokens")]
#[case::plural_bearer_tokens("bearer_tokens")]
#[case::plural_session_tokens("session_tokens")]
#[case::plural_api_tokens("api_tokens")]
#[case::plural_secret_tokens("secret_tokens")]
#[case::plural_unknown_qualifier("github_tokens")]
#[case::plural_count_and_credential_word("prompt_session_tokens")]
#[case::newline_in_key("note\napi_key")]
#[case::newline_before_suffix("first\nsecond_token")]
fn sensitive_key_names_are_redacted(#[case] key: &str) {
    let r = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap();
    assert_eq!(
        r.try_redact_structured(Some(key), "plain-value").unwrap(),
        REDACTED
    );
}

#[rstest::rstest]
#[case::max_tokens("max_tokens")]
#[case::prompt_tokens("prompt_tokens")]
#[case::completion_tokens("completion_tokens")]
#[case::total_tokens("total_tokens")]
#[case::max_completion_tokens("max_completion_tokens")]
#[case::cached_tokens("cached_tokens")]
#[case::reasoning_tokens("reasoning_tokens")]
#[case::cache_read_input_tokens("cache_read_input_tokens")]
#[case::cache_creation_input_tokens("cache_creation_input_tokens")]
#[case::max_output_tokens("Max-Output-Tokens")]
#[case::ratelimit_remaining_tokens("x-ratelimit-remaining-tokens")]
#[case::other_plural("input-tokens")]
#[case::bare_plural("tokens")]
#[case::glued_plural("xtokens")]
#[case::message("message")]
fn count_and_plain_fields_keep_their_value(#[case] key: &str) {
    let r = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap();
    assert_eq!(
        r.try_redact_structured(Some(key), "it's\n\"fine\"")
            .unwrap(),
        "it's\n\"fine\""
    );
}

#[rstest::rstest]
#[case::token_only(
    "https://ghp_abcdef123456@github.com/o/r",
    "https://REDACTED@github.com/o/r"
)]
#[case::user_and_password("https://user:pass@github.com/o/r", "https://REDACTED@github.com/o/r")]
#[case::no_userinfo("https://github.com/o/r@v1", "https://github.com/o/r@v1")]
fn url_userinfo_is_redacted_and_the_host_kept(#[case] input: &str, #[case] expected: &str) {
    let r = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap();
    assert_eq!(r.redact(input), expected);
}
