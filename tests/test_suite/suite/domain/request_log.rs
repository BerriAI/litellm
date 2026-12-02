use std::net::IpAddr;

use jiff::Timestamp;
use litellm_domain::admin::settings::BodyMode;
use litellm_domain::ids::{OrgId, RequestId, TeamId};
use litellm_domain::request_log::PatternLimits;
use litellm_domain::request_log::redaction::{BodyRedactor, redact_error_message};
use litellm_domain::request_log::retention::{check_patterns, stricter_mode};
use litellm_domain::request_log::{
    AuthFailureDetailLimiter, BodyDecision, ClientKind, GuardrailEffect, Outcome, OutcomeInput,
    RequestLogRecord, RetentionPolicy, RollupKey, RouteFamily, SampleDecision, Stage, Surface,
    body_decision, classify_client, classify_outcome, decide_sample, stored_headers, truncate_body,
    truncate_text,
};
use litellm_util::redaction::SecretRedactor;
use ulid::Ulid;

fn input(status: u16, code: Option<&str>, cancelled: bool, stage: Stage) -> OutcomeInput<'_> {
    OutcomeInput {
        http_status: status,
        error_code: code,
        cancelled_by_client: cancelled,
        stage,
    }
}

#[test]
fn classify_outcome_table() {
    let stages = [
        Stage::Auth,
        Stage::Admission,
        Stage::Dispatch,
        Stage::Settlement,
    ];
    let table: [(u16, Outcome); 12] = [
        (200, Outcome::Success),
        (401, Outcome::RejectedAuth),
        (403, Outcome::RejectedForbidden),
        (400, Outcome::RejectedInvalid),
        (404, Outcome::RejectedInvalid),
        (413, Outcome::RejectedInvalid),
        (422, Outcome::RejectedInvalid),
        (429, Outcome::RejectedRateLimit),
        (402, Outcome::RejectedBudget),
        (502, Outcome::UpstreamError),
        (503, Outcome::Unavailable),
        (409, Outcome::RejectedInvalid),
    ];
    for stage in stages {
        for (status, want) in table {
            assert_eq!(
                classify_outcome(&input(status, None, false, stage)),
                want,
                "{status}"
            );
            assert_eq!(
                classify_outcome(&input(status, None, true, stage)),
                Outcome::ClientCancelled,
                "a cancelled client wins over {status}"
            );
        }
    }
    assert_eq!(
        classify_outcome(&input(500, None, false, Stage::Admission)),
        Outcome::GatewayError
    );
    assert_eq!(
        classify_outcome(&input(500, None, false, Stage::Dispatch)),
        Outcome::UpstreamError
    );
    assert_eq!(
        classify_outcome(&input(
            500,
            Some("upstream_failed"),
            false,
            Stage::Settlement
        )),
        Outcome::UpstreamError
    );
    assert_eq!(
        classify_outcome(&input(200, Some("stream_failed"), false, Stage::Dispatch)),
        Outcome::UpstreamError,
        "a stream that failed after its commit point is an upstream error"
    );
}

#[test]
fn outcome_names_round_trip() {
    for outcome in [
        Outcome::Success,
        Outcome::ClientCancelled,
        Outcome::RejectedAuth,
        Outcome::RejectedForbidden,
        Outcome::RejectedInvalid,
        Outcome::RejectedRateLimit,
        Outcome::RejectedBudget,
        Outcome::UpstreamError,
        Outcome::GatewayError,
        Outcome::Unavailable,
    ] {
        assert_eq!(outcome.name().parse::<Outcome>(), Ok(outcome));
    }
}

fn policy(mode: BodyMode) -> RetentionPolicy {
    RetentionPolicy {
        body_mode: mode,
        ..RetentionPolicy::default()
    }
}

#[test]
fn auth_failure_never_stores_a_body() {
    for mode in [BodyMode::None, BodyMode::ErrorsOnly, BodyMode::All] {
        assert_eq!(
            body_decision(
                &policy(mode),
                Outcome::RejectedAuth,
                true,
                GuardrailEffect::None
            ),
            BodyDecision::None
        );
    }
}

#[test]
fn no_principal_never_stores_a_body() {
    assert_eq!(
        body_decision(
            &policy(BodyMode::All),
            Outcome::Success,
            false,
            GuardrailEffect::None
        ),
        BodyDecision::None
    );
}

#[test]
fn guardrail_masked_stores_only_the_masked_version_and_blocked_output_never() {
    assert_eq!(
        body_decision(
            &policy(BodyMode::All),
            Outcome::Success,
            true,
            GuardrailEffect::Masked
        ),
        BodyDecision::Store {
            masked_only: true,
            include_upstream: false
        }
    );
    assert_eq!(
        body_decision(
            &policy(BodyMode::All),
            Outcome::Success,
            true,
            GuardrailEffect::Blocked
        ),
        BodyDecision::None
    );
    assert_eq!(
        body_decision(
            &policy(BodyMode::All),
            Outcome::Success,
            true,
            GuardrailEffect::None
        ),
        BodyDecision::Store {
            masked_only: false,
            include_upstream: false
        }
    );
}

#[test]
fn errors_only_mode_skips_successful_bodies() {
    let p = policy(BodyMode::ErrorsOnly);
    assert_eq!(
        body_decision(&p, Outcome::Success, true, GuardrailEffect::None),
        BodyDecision::None
    );
    assert!(matches!(
        body_decision(&p, Outcome::UpstreamError, true, GuardrailEffect::None),
        BodyDecision::Store { .. }
    ));
    assert_eq!(
        body_decision(
            &policy(BodyMode::None),
            Outcome::UpstreamError,
            true,
            GuardrailEffect::None
        ),
        BodyDecision::None
    );
}

#[test]
fn stored_headers_are_a_whitelist_and_strip_credentials() {
    let h = |n: &str| (n.to_owned(), "v".to_owned());
    let kept = stored_headers(&[
        h("Content-Type"),
        h("User-Agent"),
        h("anthropic-beta"),
        h("openai-beta"),
        h("Authorization"),
        h("x-api-key"),
        h("Cookie"),
        h("x-forwarded-for"),
        h("x-custom"),
    ]);
    let names: Vec<&str> = kept.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "content-type",
            "user-agent",
            "anthropic-beta",
            "openai-beta"
        ]
    );
}

#[test]
fn tighten_never_loosens() {
    let platform = RetentionPolicy {
        body_mode: BodyMode::ErrorsOnly,
        body_retention_days: 10,
        max_body_bytes: 1000,
        success_sample_rate: 0.5,
        ..RetentionPolicy::default()
    };
    let wider = RetentionPolicy {
        body_mode: BodyMode::All,
        body_retention_days: 30,
        max_body_bytes: 5000,
        store_upstream_request: true,
        success_sample_rate: 1.0,
        ..RetentionPolicy::default()
    };
    let effective = RetentionPolicy::tighten(&platform, Some(&wider), Some(&wider));
    assert_eq!(effective, platform, "a wider layer changes nothing");
    let narrower = RetentionPolicy {
        body_mode: BodyMode::None,
        body_retention_days: 3,
        max_body_bytes: 100,
        success_sample_rate: 0.1,
        ..RetentionPolicy::default()
    };
    let effective = RetentionPolicy::tighten(&platform, Some(&narrower), None);
    assert_eq!(effective.body_mode, BodyMode::None);
    assert_eq!(effective.body_retention_days, 3);
    assert_eq!(effective.max_body_bytes, 100);
    assert!((effective.success_sample_rate - 0.1).abs() < f64::EPSILON);
    assert_eq!(
        stricter_mode(BodyMode::All, BodyMode::ErrorsOnly),
        BodyMode::ErrorsOnly
    );
    assert_eq!(wider.loosens(&platform), Some("body_mode"));
    assert_eq!(narrower.loosens(&platform), None);
    let mut upstream = narrower.clone();
    upstream.store_upstream_request = true;
    assert_eq!(upstream.loosens(&platform), Some("store_upstream_request"));
}

#[test]
fn retention_validation_bounds() {
    let mut p = RetentionPolicy::default();
    assert!(p.validate(30, &PatternLimits::default()).is_ok());
    p.body_retention_days = 0;
    assert!(p.validate(30, &PatternLimits::default()).is_err());
    p.body_retention_days = 31;
    assert!(p.validate(30, &PatternLimits::default()).is_err());
    p.body_retention_days = 30;
    assert!(p.validate(30, &PatternLimits::default()).is_ok());
}

#[test]
fn extra_patterns_over_count_length_or_compile_size_are_rejected() {
    assert!(check_patterns(&vec!["a".to_owned(); 50], &PatternLimits::default()).is_ok());
    assert!(check_patterns(&vec!["a".to_owned(); 51], &PatternLimits::default()).is_err());
    assert!(check_patterns(&["a".repeat(501)], &PatternLimits::default()).is_err());
    assert!(check_patterns(&["(".to_owned()], &PatternLimits::default()).is_err());
    assert!(
        check_patterns(&["(a{1000}){1000}".to_owned()], &PatternLimits::default()).is_err(),
        "over the compile size limit"
    );
    let mut p = RetentionPolicy::default();
    p.redaction.extra_patterns = vec!["(a{1000}){1000}".to_owned()];
    assert!(p.validate(30, &PatternLimits::default()).is_err());
}

#[test]
fn error_message_is_redacted_by_the_secret_redactor_and_bounded_to_2_kib() {
    let redactor = SecretRedactor::new(16).expect("redactor");
    let secret = "sk-abcdefghijklmnopqrstuvwxyz0123456789";
    let out = redact_error_message(&redactor, &format!("failed with {secret} at /etc/passwd"));
    assert!(!out.contains(secret) && !out.contains("/etc/passwd"));
    let long = redact_error_message(&redactor, &"é".repeat(5000));
    assert!(long.len() <= 2048 && long.is_char_boundary(long.len()));
}

#[test]
fn body_redactor_applies_the_extra_patterns() {
    let redactor = SecretRedactor::new(16).expect("redactor");
    let mut p = RetentionPolicy::default();
    p.redaction.extra_patterns = vec![r"\d{4}-\d{4}".to_owned()];
    let r = BodyRedactor::new(&redactor, &p).expect("compiles");
    let (out, hits) = r.redact("card 1234-5678 and 1111-2222");
    assert_eq!(out, "card REDACTED and REDACTED");
    assert_eq!(hits, 2);
}

#[test]
fn user_agent_and_requested_model_are_truncated_on_char_boundaries() {
    let ua = "é".repeat(200);
    let cut = truncate_text(&ua, 256);
    assert!(cut.len() <= 256 && cut.len().is_multiple_of(2));
    assert_eq!(truncate_text("short", 256), "short");
}

fn ip(n: u8) -> IpAddr {
    IpAddr::from([10, 0, 0, n])
}

fn at(ms: i64) -> Timestamp {
    Timestamp::from_millisecond(1_700_000_000_000 + ms).expect("timestamp")
}

#[test]
fn auth_failure_detail_limiter_is_50_per_second_per_instance_and_20_per_minute_per_ip() {
    let mut limiter = AuthFailureDetailLimiter::new(50, 20);
    let kept = |l: &mut AuthFailureDetailLimiter, n: u8, ms: i64| {
        decide_sample(Outcome::RejectedAuth, 1.0, 0, l, ip(n), at(ms))
    };
    // One IP: 20 rows a minute.
    let mut count = 0;
    for i in 0..30 {
        if kept(&mut limiter, 1, i) == (SampleDecision::Keep { weight: 1 }) {
            count += 1;
        }
    }
    assert_eq!(count, 20);
    assert_eq!(kept(&mut limiter, 1, 59_000), SampleDecision::RollupOnly);
    assert_eq!(
        kept(&mut limiter, 1, 61_000),
        SampleDecision::Keep { weight: 1 },
        "the window slides"
    );
    // Many IPs: 50 rows a second per instance.
    let mut limiter = AuthFailureDetailLimiter::new(50, 20);
    let mut count = 0;
    for n in 0..100u8 {
        if kept(&mut limiter, n, 0) == (SampleDecision::Keep { weight: 1 }) {
            count += 1;
        }
    }
    assert_eq!(count, 50);
    assert_eq!(
        kept(&mut limiter, 200, 1_000),
        SampleDecision::Keep { weight: 1 }
    );
}

#[test]
fn non_auth_failures_are_always_kept() {
    let mut limiter = AuthFailureDetailLimiter::new(0, 0);
    for outcome in [
        Outcome::ClientCancelled,
        Outcome::RejectedForbidden,
        Outcome::RejectedInvalid,
        Outcome::RejectedRateLimit,
        Outcome::RejectedBudget,
        Outcome::UpstreamError,
        Outcome::GatewayError,
        Outcome::Unavailable,
    ] {
        assert_eq!(
            decide_sample(outcome, 0.0, 0, &mut limiter, ip(1), at(0)),
            SampleDecision::Keep { weight: 1 }
        );
    }
}

#[test]
fn success_sampling_weight_is_the_inverse_rate_and_zero_rate_keeps_nothing() {
    let mut limiter = AuthFailureDetailLimiter::new(50, 20);
    let mut decide = |rate: f64, draw: u64| {
        decide_sample(Outcome::Success, rate, draw, &mut limiter, ip(1), at(0))
    };
    assert_eq!(decide(0.0, 0), SampleDecision::RollupOnly);
    assert_eq!(decide(1.0, u64::MAX), SampleDecision::Keep { weight: 1 });
    assert_eq!(decide(0.1, 0), SampleDecision::Keep { weight: 10 });
    assert_eq!(decide(0.1, u64::MAX), SampleDecision::RollupOnly);
    assert_eq!(decide(0.25, 0), SampleDecision::Keep { weight: 4 });
    assert_eq!(decide(f64::NAN, 0), SampleDecision::RollupOnly);
}

#[test]
fn truncation_respects_utf8_and_sets_the_flag() {
    let (same, cut) = truncate_body(b"abc", 3);
    assert_eq!((same.as_slice(), cut), (b"abc".as_slice(), false));
    let text = "aé".as_bytes(); // 3 bytes, the é is bytes 1..3
    let (out, cut) = truncate_body(text, 2);
    assert_eq!((out.as_slice(), cut), (b"a".as_slice(), true));
    assert!(std::str::from_utf8(&out).is_ok());
}

fn record(outcome: Outcome) -> RequestLogRecord {
    RequestLogRecord {
        request_id: RequestId::from_ulid(Ulid::new()),
        started_at: at(0),
        ended_at: at(15),
        ttft_ms: Some(5),
        instance_id: None,
        surface: Surface::Inference,
        route_family: RouteFamily::new("chat").expect("family"),
        http_status: 200,
        outcome,
        error_code: None,
        error_message: None,
        upstream_status: None,
        key_id: None,
        key_prefix: None,
        org_id: Some(OrgId::new(Ulid::new())),
        team_id: Some(TeamId::new(Ulid::new())),
        project_id: None,
        user_id: None,
        service_account_id: None,
        end_user_id: None,
        agent_id: None,
        client_ip: Some(ip(1)),
        user_agent: Some("claude-code/1.0".to_owned()),
        session_id: None,
        tags: vec![],
        requested_model: None,
        requested_group_id: None,
        served_group_id: None,
        deployment_id: None,
        provider: Some("openai".to_owned()),
        attempts: 1,
        fallback_used: false,
        cache_hit: false,
        stream: false,
        usage_summary: None,
        cost_display: None,
        trace_id: None,
        mcp_server_id: None,
        tool_name: None,
        guardrails: vec![],
        body_stored: false,
        sample_weight: 1,
    }
}

#[test]
fn rollup_key_for_auth_failure_has_no_tenant_dimension_and_no_ip() {
    let ok = RollupKey::from_record(&record(Outcome::Success));
    assert!(ok.org_id.is_some() && ok.team_id.is_some() && ok.provider.is_some());
    assert_eq!(ok.client_kind, ClientKind::ClaudeCode);
    let failed = RollupKey::from_record(&record(Outcome::RejectedAuth));
    assert!(failed.org_id.is_none() && failed.team_id.is_none() && failed.provider.is_none());
    assert!(
        failed.key_id.is_none() && failed.user_id.is_none() && failed.served_group_id.is_none()
    );
    assert_eq!(record(Outcome::Success).duration_ms(), 15);
}

#[test]
fn client_kind_table() {
    let table = [
        ("claude-code/2.0 (cli)", ClientKind::ClaudeCode),
        ("codex_cli_rs/0.1", ClientKind::Codex),
        ("Cursor/0.40", ClientKind::Cursor),
        ("Anthropic/Python 0.40", ClientKind::AnthropicSdk),
        ("OpenAI/Python 1.50", ClientKind::OpenAiSdk),
        ("curl/8.4.0", ClientKind::Curl),
        ("Mozilla/5.0 (Macintosh)", ClientKind::Browser),
        ("", ClientKind::Other),
        ("my-tool", ClientKind::Other),
    ];
    for (ua, want) in table {
        assert_eq!(classify_client(ua), want, "{ua}");
    }
    for kind in [ClientKind::ClaudeCode, ClientKind::Other, ClientKind::Curl] {
        assert_eq!(kind.name().parse::<ClientKind>(), Ok(kind));
    }
}

fn sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn cost_display_is_never_aggregated() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates");
    let mut files = Vec::new();
    sources(&root, &mut files);
    assert!(!files.is_empty());
    for file in files {
        let path = file.to_string_lossy().replace('\\', "/");
        let text = std::fs::read_to_string(&file).expect("source");
        if !text.contains("cost_display") {
            continue;
        }
        let allowed = path.contains("/domain/src/request_log/")
            || path.contains("/infra-postgres/src/request_log/")
            || path.contains("/app/src/request_log/")
            || path.contains("/ports/src/request_log")
            || path.contains("/api-http/src/request_log_mw")
            || path.contains("/app/src/admin/request_logs")
            || path.contains("/api-http/src/admin/request_logs")
            || path.contains("/app/src/session_summary")
            || path.contains("/ports/src/session_summary")
            || path.contains("/infra-redis/src/session_summary")
            || path.contains("/api-http/src/session_summary")
            || path.contains("/cli/src/cmd/statusline")
            || path.contains("/client/src/data/sessions")
            || path.contains("/app/src/inference/");
        assert!(
            allowed,
            "{path} mentions cost_display outside the request log modules"
        );
        for line in text.lines().filter(|l| l.contains("cost_display")) {
            let upper = line.to_ascii_uppercase();
            assert!(
                !upper.contains("SUM(") && !upper.contains("AVG("),
                "{path}: cost_display inside an aggregate: {line}"
            );
        }
    }
}

#[test]
fn retention_days_use_the_retention_cap_minimum() {
    let layer = |days: u32| RetentionPolicy {
        body_retention_days: days,
        ..RetentionPolicy::default()
    };
    let (platform, org, team) = (layer(30), layer(14), layer(60));
    let effective = RetentionPolicy::tighten(&platform, Some(&org), Some(&team));
    assert_eq!(
        effective.body_retention_days, 14,
        "the smallest layer wins, a team cannot widen"
    );
    assert_eq!(
        RetentionPolicy::tighten(&platform, None, Some(&team)).body_retention_days,
        30
    );
    let limits = PatternLimits::default();
    assert!(
        layer(14).validate(14, &limits).is_ok(),
        "the cap itself is allowed"
    );
    let above = layer(15)
        .validate(14, &limits)
        .expect_err("one day above the cap");
    assert_eq!(above.path, "body_retention_days");
    assert!(
        layer(0).validate(14, &limits).is_err(),
        "zero days is no retention, not unlimited"
    );
}
