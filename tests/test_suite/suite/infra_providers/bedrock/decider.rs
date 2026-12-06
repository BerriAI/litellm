//! The `strands_decider` decisions adapter (AgentCore runtime, SystemOne wire). The reference is
//! `litellm/llms/strands_decider/decisions/transformation.py`; the upstream is the `Fake` of the
//! parent module (narrow D2 exception): bodies follow the reference, no byte is claimed to be a
//! runtime's. An organization's endpoint can only be an official host, so the positive host case
//! stops at a signer that records the scope it is asked for and then refuses.

use litellm_domain::decisions::ir::{IrAnswer, IrRequest};
use litellm_domain::decisions::systemone;
use litellm_infra_providers_aws::{
    DECIDER_ID, DeciderAdapter, PARAM_RUNTIME_ARN, PARAM_SESSION_ID,
};
use litellm_ports::decisions::{DecisionsCall, DecisionsProvider};
use litellm_ports::media::MediaBody;

use super::p5_aws_services::{Rejecting, organization, unsent};
use super::*;

const ARN: &str = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/agent_1-x";
const ENCODED_PATH: &str = "/runtimes/arn%3Aaws%3Abedrock-agentcore%3Aus-east-1%3A123456789012%3Aruntime%2Fagent_1-x/invocations";
const SESSION: &str = "x-amzn-bedrock-agentcore-runtime-session-id";

fn adapter_under_test() -> DeciderAdapter {
    DeciderAdapter::new(BedrockDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 0,
    })
    .unwrap()
}

fn deployment(base: &str, params: &[(&str, &str)]) -> Target {
    let mut target = Target::new(base, "strands-agent", params);
    target.row.provider = DECIDER_ID.to_owned();
    target
}

fn with_arn<'a>(arn: &'a str, rest: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
    [(PARAM_RUNTIME_ARN, arn)]
        .into_iter()
        .chain(rest.iter().copied())
        .collect()
}

fn request() -> IrRequest {
    systemone::to_ir(
        &systemone::parse(&json!({
            "state": "the ticket",
            "questions": { "urgent": { "type": "noul", "instructions": "Is it urgent?" } },
        }))
        .unwrap(),
    )
}

fn answered() -> Behavior {
    json_reply(&json!({
        "model": "m",
        "answers": { "urgent": { "type": "noul", "noul": 0.25 } },
        "usage": { "input_tokens": 10, "output_tokens": 4 },
    }))
}

async fn decide(
    target: &Target,
    credentials: &ResolvedCredentials,
    client_headers: litellm_ports::provider::ClientHeaders,
) -> Result<litellm_domain::decisions::ir::IrResponse, UpstreamError> {
    let view = target.view();
    let span = tracing::Span::none();
    let call = Call {
        client_headers,
        ..call(
            DecisionsCall { request: request() },
            &view,
            credentials,
            &span,
        )
    };
    adapter_under_test()
        .decide(call)
        .await
        .map(|(response, _)| response)
}

async fn decide_plain(
    target: &Target,
    credentials: &ResolvedCredentials,
) -> Result<litellm_domain::decisions::ir::IrResponse, UpstreamError> {
    decide(target, credentials, Default::default()).await
}

const PINNED_SESSION: &str = "tenant_session-0123456789-0123456789-ab";

/// A gateway-built session id: the prefix and a ULID, at least AgentCore's 33 characters.
fn assert_fresh_session(value: &str) {
    let ulid = value.strip_prefix("litellm-decider-").unwrap_or_default();
    assert!(ulid.len() == 26 && value.len() >= 33, "{value}");
    assert!(
        ulid.bytes().all(|byte| byte.is_ascii_alphanumeric()),
        "{value}"
    );
}

#[tokio::test]
async fn the_runtime_is_invoked_at_its_encoded_arn_under_a_signature_for_agentcore() {
    let fake = Fake::start(vec![answered()]).await;
    let target = deployment(&fake.base, &with_arn(ARN, &[]));
    let response = decide_plain(&target, &sigv4()).await.unwrap();
    assert!(matches!(response.answers[0], IrAnswer::Predicate { .. }));
    let sent = fake.only();
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", ENCODED_PATH)
    );
    let body = sent.json();
    assert_eq!(body["state"], "the ticket");
    assert_eq!(body["model"], "strands-agent");
    assert!(body["questions"]["urgent"].is_object(), "{body}");
    let authorization = &sent.headers["authorization"];
    assert!(
        authorization.contains("/us-east-1/bedrock-agentcore/aws4_request"),
        "{authorization}"
    );
    assert!(
        authorization.contains(SESSION),
        "the session header is signed: {authorization}"
    );
    assert_fresh_session(&sent.headers[SESSION]);
}

#[tokio::test]
async fn two_requests_on_one_deployment_get_different_sessions_and_the_opt_in_pins_one() {
    let fake = Fake::start(vec![answered()]).await;
    let open = deployment(&fake.base, &with_arn(ARN, &[]));
    decide_plain(&open, &sigv4()).await.unwrap();
    decide_plain(&open, &sigv4()).await.unwrap();
    let seen = fake.requests();
    assert_eq!(seen.len(), 2);
    assert_fresh_session(&seen[0].headers[SESSION]);
    assert_fresh_session(&seen[1].headers[SESSION]);
    assert_ne!(seen[0].headers[SESSION], seen[1].headers[SESSION]);

    let pinned_fake = Fake::start(vec![answered()]).await;
    let pinned = deployment(
        &pinned_fake.base,
        &with_arn(ARN, &[(PARAM_SESSION_ID, PINNED_SESSION)]),
    );
    decide_plain(&pinned, &sigv4()).await.unwrap();
    decide_plain(&pinned, &sigv4()).await.unwrap();
    let seen = pinned_fake.requests();
    assert_eq!(seen[0].headers[SESSION], PINNED_SESSION);
    assert_eq!(seen[1].headers[SESSION], PINNED_SESSION);
}

#[tokio::test]
async fn the_session_id_is_the_deployments_and_never_the_clients() {
    let fake = Fake::start(vec![answered()]).await;
    let target = deployment(
        &fake.base,
        &with_arn(ARN, &[(PARAM_SESSION_ID, PINNED_SESSION)]),
    );
    let client_headers = litellm_ports::provider::ClientHeaders {
        api_version: Some("2026-10-21".to_owned()),
        anthropic_beta: Some("x".to_owned()),
    };
    decide(&target, &sigv4(), client_headers).await.unwrap();
    let sent = fake.only();
    assert_eq!(sent.headers[SESSION], PINNED_SESSION);
    assert!(!sent.headers.contains_key("anthropic-version"));
    assert!(!sent.headers.contains_key("anthropic-beta"));

    let long = "s".repeat(257);
    for bad in [
        "",
        "short_session",
        "a b",
        "a\r\nx-amz-target: y",
        long.as_str(),
    ] {
        let fake = Fake::start(vec![answered()]).await;
        let target = deployment(&fake.base, &with_arn(ARN, &[(PARAM_SESSION_ID, bad)]));
        let error = decide_plain(&target, &sigv4()).await.unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{bad:?}"
        );
        assert!(fake.requests().is_empty(), "{bad:?}");
    }
}

#[tokio::test]
async fn a_runtime_arn_of_the_wrong_shape_is_refused_before_anything_is_sent() {
    let bad = [
        "arn:aws:bedrock-agentcore:us-east-1:12345:runtime/a",
        "arn:aws:bedrock-agentcore:us-east-1:12345678901x:runtime/a",
        "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/../x",
        "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/a/b",
        "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/",
        "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/a%2Fb",
        "arn:aws-evil:bedrock-agentcore:us-east-1:123456789012:runtime/a",
        "arn:aws:bedrock:us-east-1:123456789012:runtime/a",
        "arn:aws-cn:bedrock-agentcore:us-east-1:123456789012:runtime/a",
        "arn:aws:bedrock-agentcore:cn-north-1:123456789012:runtime/a",
        "arn:aws-us-gov:bedrock-agentcore:us-east-1:123456789012:runtime/a",
        "arn:aws:bedrock-agentcore:US-EAST-1:123456789012:runtime/a",
        "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/a:extra",
        "https://attacker.test/runtimes/x",
        "",
    ];
    for arn in bad {
        let fake = Fake::start(vec![answered()]).await;
        let target = deployment(&fake.base, &with_arn(arn, &[]));
        let error = decide_plain(&target, &sigv4()).await.unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{arn:?}"
        );
        assert!(fake.requests().is_empty(), "{arn:?}");
    }
    let fake = Fake::start(vec![answered()]).await;
    let missing = deployment(&fake.base, &[]);
    let error = decide_plain(&missing, &sigv4()).await.unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn the_partitions_the_arn_names_are_the_ones_it_may_sign_for() {
    for (arn, region) in [
        (
            "arn:aws-cn:bedrock-agentcore:cn-north-1:123456789012:runtime/a",
            "cn-north-1",
        ),
        (
            "arn:aws-us-gov:bedrock-agentcore:us-gov-west-1:123456789012:runtime/a",
            "us-gov-west-1",
        ),
    ] {
        let fake = Fake::start(vec![answered()]).await;
        let target = deployment(&fake.base, &with_arn(arn, &[]));
        decide_plain(&target, &sigv4()).await.unwrap();
        let authorization = fake.only().headers["authorization"].clone();
        assert!(
            authorization.contains(&format!("/{region}/bedrock-agentcore/aws4_request")),
            "{authorization}"
        );
    }
}

#[tokio::test]
async fn the_region_parameter_and_an_official_host_must_agree_with_the_arn() {
    let cases = [
        ("http://127.0.0.1:9", &[("region", "us-west-2")][..]),
        ("https://bedrock-agentcore.us-west-2.amazonaws.com", &[][..]),
        (
            "https://bedrock-agentcore.cn-north-1.amazonaws.com.cn",
            &[][..],
        ),
        (
            "https://bedrock-agentcore.us-east-1.amazonaws.com.cn",
            &[][..],
        ),
    ];
    for (base, extra) in cases {
        let target = deployment(base, &with_arn(ARN, extra));
        let (signer, credentials) = Rejecting::new();
        let error = decide_plain(&target, &credentials).await.unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{base}"
        );
        assert!(signer.seen().is_empty(), "{base}");
    }
}

#[tokio::test]
async fn an_organizations_endpoint_must_be_an_official_agentcore_host_in_the_arns_region() {
    let hosts = [
        ("https://bedrock-agentcore.us-east-1.amazonaws.com", true),
        (
            "https://bedrock-agentcore-fips.us-east-1.amazonaws.com",
            true,
        ),
        ("http://bedrock-agentcore.us-east-1.amazonaws.com", false),
        (
            "https://bedrock-agentcore.us-east-1.amazonaws.com:8443",
            false,
        ),
        (
            "https://bedrock-agentcore.us-east-1.amazonaws.com.evil.test",
            false,
        ),
        ("https://polly.us-east-1.amazonaws.com", false),
        ("https://bedrock-runtime.us-east-1.amazonaws.com", false),
        ("https://127.0.0.1", false),
    ];
    for (base, allowed) in hosts {
        let mut target = deployment(base, &with_arn(ARN, &[]));
        organization(&mut target);
        let (signer, credentials) = Rejecting::new();
        let error = decide_plain(&target, &credentials).await.unwrap_err();
        if allowed {
            assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false), "{base}");
            assert_eq!(
                signer.seen()[0].0.as_str().to_owned() + "/" + &signer.seen()[0].1,
                "bedrock-agentcore/us-east-1",
                "{base}"
            );
        } else {
            assert_eq!(
                unsent(&error),
                (UpstreamErrorClass::Server, false),
                "{base}"
            );
            assert!(signer.seen().is_empty(), "{base}");
        }
    }
}

#[tokio::test]
async fn an_organization_without_a_credential_never_falls_back_to_a_platform_one() {
    let fake = Fake::start(vec![answered()]).await;
    let mut target = deployment(
        "https://bedrock-agentcore.us-east-1.amazonaws.com",
        &with_arn(ARN, &[]),
    );
    organization(&mut target);
    let error = decide_plain(&target, &ResolvedCredentials::None)
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Auth, false));
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn a_deployment_key_is_sent_as_the_bearer_and_the_request_is_not_signed() {
    let fake = Fake::start(vec![answered()]).await;
    let target = deployment(&fake.base, &with_arn(ARN, &[]));
    let credentials = adapter_under_test()
        .credentials_for(&SecretValue::new("runtime-key"))
        .unwrap();
    decide_plain(&target, &credentials).await.unwrap();
    let sent = fake.only();
    assert_eq!(sent.headers["authorization"], "Bearer runtime-key");
    assert!(!sent.headers.contains_key("x-amz-date"));
    assert_fresh_session(&sent.headers[SESSION]);
}

#[tokio::test]
async fn an_error_the_runtime_reports_maps_to_the_class_of_its_code() {
    for (code, class) in [
        ("bad_request", UpstreamErrorClass::BadRequest),
        ("invalid_request", UpstreamErrorClass::BadRequest),
        ("loading", UpstreamErrorClass::Overloaded),
        ("boom", UpstreamErrorClass::Server),
    ] {
        let fake = Fake::start(vec![json_reply(&json!({
            "error": {"code": code, "message": "detail"}, "answers": null
        }))])
        .await;
        let target = deployment(&fake.base, &with_arn(ARN, &[]));
        let error = decide_plain(&target, &sigv4()).await.unwrap_err();
        assert_eq!(
            (error.class, error.status, error.sent),
            (class, None, true),
            "{code}"
        );
        assert_eq!(error.provider_code.as_deref(), Some(code));
    }
}

#[tokio::test]
async fn an_answer_is_read_by_the_questions_the_caller_asked() {
    let fake = Fake::start(vec![json_reply(&json!({
        "model": "m", "answers": {}, "usage": { "input_tokens": 1, "output_tokens": 1 }
    }))])
    .await;
    let target = deployment(&fake.base, &with_arn(ARN, &[]));
    let response = decide_plain(&target, &sigv4()).await.unwrap();
    assert_eq!(response.answers.len(), 1);
    assert!(
        format!("{:?}", response.answers[0]).contains("Refusal"),
        "a question the runtime did not answer is a refusal: {:?}",
        response.answers[0]
    );
    let unreadable = Fake::start(vec![json_reply(&json!({"surprise": true}))]).await;
    let target = deployment(&unreadable.base, &with_arn(ARN, &[]));
    let error = decide_plain(&target, &sigv4()).await.unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn an_upstream_status_is_classified_and_a_throttle_is_not_billed() {
    let fake = Fake::start(vec![error_reply(
        429,
        "ThrottlingException",
        r#"{"message":"slow down"}"#,
    )])
    .await;
    let target = deployment(&fake.base, &with_arn(ARN, &[]));
    let error = decide_plain(&target, &sigv4()).await.unwrap_err();
    assert_eq!(
        (error.class, error.status, error.sent),
        (UpstreamErrorClass::RateLimited, Some(429), true)
    );
    let zero = adapter_under_test().proven_zero_statuses(&target.view());
    assert!(zero.contains(&429) && !zero.contains(&500));
}

#[test]
fn the_decisions_call_is_bounded_by_its_counted_input_and_its_questions() {
    let adapter = adapter_under_test();
    let target = deployment("http://127.0.0.1:1", &with_arn(ARN, &[]));
    let frozen = |input_tokens| FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Media(MediaBody::Decisions(DecisionsCall { request: request() })),
        raw: Bytes::new(),
        input_tokens,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    };
    let unpriced = adapter
        .bound(&target.view(), &frozen(Some(10)), &price())
        .unwrap_err();
    assert_eq!(unpriced.reason, "price_missing");
    let speech = FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Media(MediaBody::Speech(
            serde_json::from_value(json!({"model": "m", "input": "x", "voice": "alloy"})).unwrap(),
        )),
        ..frozen(Some(10))
    };
    // Ruling 118: an unpriced model is refused for its price before its protocol is read.
    assert_eq!(
        adapter
            .bound(&target.view(), &speech, &price())
            .unwrap_err()
            .reason,
        "price_missing"
    );
}
