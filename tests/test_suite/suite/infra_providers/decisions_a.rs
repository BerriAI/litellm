//! Task 15b: the decisions capability of the OpenAI-family adapters (plan P9 Task 15b, design
//! §8.23.3): the request each adapter builds in the wire it declares, the usage it reads, the
//! credential it sends, and how a failure is classified. The upstream is a recording server whose
//! answers the tests write; the answer shapes follow the reference source
//! `litellm/llms/openai/decisions/transformation.py` (OpenAI Decisions form, usage with
//! `input_tokens_details` and `output_tokens_details`), not provider bytes. Real bytes are
//! `live::decisions_a`, skipped without credentials.

use litellm_domain::cost::bound::Unboundable;
use litellm_domain::decisions::ir::{IrAnswer, IrRequest};
use litellm_domain::decisions::systemone;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::DeploymentParams;
use litellm_domain::usage::UsageSource;
use litellm_infra_providers_openai::{Flavor, OpenAiFamilies};
use litellm_ports::decisions::{DecisionsCall, DecisionsProvider};
use litellm_ports::media::MediaBody;
use litellm_ports::passthrough::{FaultKind, UpstreamFault};
use litellm_ports::provider::{
    CostBoundProvider, FrozenBody, FrozenRequest, ResolvedCredentials, UpstreamError,
};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::wire::{SECRET, ScriptedDialer, Target, bearer, call, openai_adapter, price};

fn ir(extra: Value) -> IrRequest {
    let mut body = json!({
        "state": "the ticket",
        "questions": {
            "urgent": { "type": "noul", "instructions": "Is it urgent?" },
            "kind": { "type": "choice", "instructions": "Which?",
                      "criteria": { "bug": "a defect", "feature": null } },
        },
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    systemone::to_ir(&systemone::parse(&body).unwrap())
}

fn adapter(flavor: Flavor) -> OpenAiFamilies {
    openai_adapter(
        flavor,
        ScriptedDialer::with(Err(UpstreamFault {
            kind: FaultKind::Connect,
            sent: false,
        })),
    )
}

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: OpenAiFamilies,
}

impl Rig {
    async fn openai(model: &str) -> Rig {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}/v1", server.base_url());
        Rig {
            target: Target::new("openai", &base, model),
            server,
            adapter: adapter(Flavor::OpenAi),
        }
    }

    async fn azure(model: &str, params: DeploymentParams) -> Rig {
        let server = RecordingServer::start().await.unwrap();
        Rig {
            target: Target::owned("azure", &server.base_url(), model, None, params),
            server,
            adapter: adapter(Flavor::Azure),
        }
    }

    async fn decide(
        &self,
        request: IrRequest,
        credentials: &ResolvedCredentials,
    ) -> Result<
        (
            litellm_domain::decisions::ir::IrResponse,
            litellm_domain::usage::Usage,
        ),
        UpstreamError,
    > {
        let view = self.target.view();
        let span = tracing::Span::none();
        self.adapter
            .decide(call(DecisionsCall { request }, &view, credentials, &span))
            .await
    }
}

fn answers() -> Value {
    json!({
        "model": "gpt-decider",
        "answers": [
            { "type": "choice", "name": "kind", "choice": "bug", "confidence": 0.9,
              "probabilities": [{ "value": "bug", "probability": 0.9 },
                                { "value": "feature", "probability": 0.1 }] },
            { "type": "predicate", "name": "urgent", "probability": 0.25 },
        ],
        "usage": { "input_tokens": 100, "input_tokens_details": { "cached_tokens": 30, "cache_write_tokens": 5 },
                   "output_tokens": 40, "output_tokens_details": { "reasoning_tokens": 8 },
                   "total_tokens": 140 },
    })
}

#[tokio::test]
async fn openai_request_is_built_in_the_declared_wire_form() {
    let rig = Rig::openai("gpt-decider").await;
    rig.server.queue(Reply::json(200, &answers()));
    let (response, _) = rig.decide(ir(json!({})), &bearer()).await.unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/decisions")
    );
    assert_eq!(
        sent.json(),
        json!({
            "model": "gpt-decider",
            "input": "the ticket",
            "questions": [
                { "type": "choice", "name": "kind", "instructions": "Which?",
                  "choices": [{ "value": "bug", "description": "a defect" }, { "value": "feature" }] },
                { "type": "predicate", "name": "urgent", "instructions": "Is it urgent?" },
            ],
        }),
        "the deployment's own model, the questions in the OpenAI form"
    );
    assert_eq!(sent.header("accept"), Some("application/json"));
    assert!(matches!(response.answers[0], IrAnswer::Choice { .. }));
    assert!(matches!(response.answers[1], IrAnswer::Predicate { .. }));
}

#[tokio::test]
async fn usage_is_taken_from_the_upstream_report() {
    let rig = Rig::openai("gpt-decider").await;
    rig.server.queue(Reply::json(200, &answers()));
    let (_, usage) = rig.decide(ir(json!({})), &bearer()).await.unwrap();
    assert_eq!(
        (
            usage.input_uncached,
            usage.cache_read,
            usage.cache_write_5m,
            usage.output_text,
            usage.output_reasoning,
            usage.requests,
        ),
        (70, 30, 5, 32, 8, 1)
    );
    assert_eq!(usage.usage_source, UsageSource::Upstream);
}

#[tokio::test]
async fn azure_uses_its_v1_surface_with_the_deployment_name_in_the_body() {
    let params = DeploymentParams {
        provider: [("api_version".to_owned(), "preview".to_owned())].into(),
        ..DeploymentParams::default()
    };
    let rig = Rig::azure("my-azure-deployment", params).await;
    rig.server.queue(Reply::json(200, &answers()));
    rig.decide(ir(json!({})), &bearer()).await.unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/openai/v1/decisions");
    assert_eq!(sent.query.as_deref(), Some("api-version=preview"));
    assert_eq!(sent.json()["model"], "my-azure-deployment");
}

#[tokio::test]
async fn auth_header_comes_from_the_declared_credential_only() {
    let rig = Rig::openai("gpt-decider").await;
    rig.server.queue(Reply::json(200, &answers()));
    rig.decide(ir(json!({})), &bearer()).await.unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert!(
        !String::from_utf8_lossy(&sent.body).contains(SECRET),
        "the credential is never part of the body"
    );

    let refused = rig
        .decide(ir(json!({})), &ResolvedCredentials::None)
        .await
        .unwrap_err();
    assert_eq!(refused.class, UpstreamErrorClass::Auth);
    assert!(!refused.sent);
    assert_eq!(
        rig.server.requests().len(),
        1,
        "a call without credentials is refused, not sent with the host's identity"
    );
}

#[tokio::test]
async fn a_request_the_wire_cannot_carry_is_refused_before_it_is_sent() {
    let rig = Rig::openai("gpt-decider").await;
    let with_audio = ir(json!({ "audio": ["data:audio/wav;base64,AAAA"] }));
    let refused = rig.decide(with_audio, &bearer()).await.unwrap_err();
    assert_eq!(refused.class, UpstreamErrorClass::BadRequest);
    assert!(!refused.sent);
    let single = systemone::to_ir(
        &systemone::parse(&json!({ "state": "t", "questions": {
            "q": { "type": "choice", "criteria": { "only": null } } } }))
        .unwrap(),
    );
    let refused = rig.decide(single, &bearer()).await.unwrap_err();
    assert_eq!(refused.class, UpstreamErrorClass::BadRequest);
    assert!(rig.server.requests().is_empty(), "nothing was sent");
}

#[tokio::test]
async fn unsupported_response_shape_is_a_typed_error_not_a_panic() {
    let rig = Rig::openai("gpt-decider").await;
    for body in [
        json!({ "nope": 1 }),
        json!({ "model": "m", "answers": [{ "type": "weird" }], "usage": { "input_tokens": 1,
            "output_tokens": 1, "total_tokens": 2 } }),
        json!({ "model": "m", "answers": [] }),
    ] {
        rig.server.queue(Reply::json(200, &body));
        let error = rig.decide(ir(json!({})), &bearer()).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{body}");
        assert!(error.sent, "the request had gone out");
    }
    rig.server
        .queue(Reply::bytes("application/json", b"not json"));
    assert_eq!(
        rig.decide(ir(json!({})), &bearer())
            .await
            .unwrap_err()
            .class,
        UpstreamErrorClass::Server
    );
}

#[tokio::test]
async fn a_question_the_provider_did_not_answer_is_a_refusal() {
    let rig = Rig::openai("gpt-decider").await;
    let body = json!({
        "model": "m",
        "answers": [{ "type": "refusal", "name": "kind" }],
        "usage": { "input_tokens": 1, "output_tokens": 1, "total_tokens": 2 },
    });
    rig.server.queue(Reply::json(200, &body));
    let (response, _) = rig.decide(ir(json!({})), &bearer()).await.unwrap();
    assert_eq!(response.answers.len(), 2, "one answer per question");
    assert!(
        response
            .answers
            .iter()
            .all(|answer| matches!(answer, IrAnswer::Refusal)),
        "nothing is made up for a question the provider left unanswered"
    );
}

#[tokio::test]
async fn provider_error_status_is_classified_for_retry_and_fallback() {
    let rig = Rig::openai("gpt-decider").await;
    for (status, class) in [
        (429, UpstreamErrorClass::RateLimited),
        (401, UpstreamErrorClass::Auth),
        (400, UpstreamErrorClass::BadRequest),
        (404, UpstreamErrorClass::NotFound),
        (503, UpstreamErrorClass::Overloaded),
        (500, UpstreamErrorClass::Server),
    ] {
        rig.server.queue(
            Reply::json(
                status,
                &json!({ "error": { "code": "boom", "message": "x" } }),
            )
            .with_header("retry-after", "7"),
        );
        let error = rig.decide(ir(json!({})), &bearer()).await.unwrap_err();
        assert_eq!(error.class, class, "{status}");
        assert_eq!(error.status, Some(status));
        assert!(error.sent);
        assert_eq!(error.provider_code.as_deref(), Some("boom"));
    }
}

#[tokio::test]
async fn caps_declare_images_and_leave_box_questions_to_the_deployment() {
    let rig = Rig::openai("gpt-decider").await;
    let caps = rig.adapter.caps(&rig.target.view());
    assert!(caps.images.is_some() && caps.safety_identifier);
    assert!(!caps.assets && !caps.audio && !caps.video);
    assert!(
        !caps.box_questions,
        "off unless the deployment says its model takes them"
    );
    let params = DeploymentParams {
        provider: [("box_questions".to_owned(), "true".to_owned())].into(),
        ..DeploymentParams::default()
    };
    let boxed = Rig::azure("d", params).await;
    assert!(boxed.adapter.caps(&boxed.target.view()).box_questions);
    let off = DeploymentParams {
        provider: [("box_questions".to_owned(), "false".to_owned())].into(),
        ..DeploymentParams::default()
    };
    let unboxed = Rig::azure("d", off).await;
    assert!(
        !unboxed.adapter.caps(&unboxed.target.view()).box_questions,
        "only the value true turns it on"
    );
}

fn frozen(request: IrRequest, input_tokens: Option<u64>) -> FrozenRequest {
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Media(MediaBody::Decisions(DecisionsCall { request })),
        raw: bytes::Bytes::new(),
        input_tokens,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    }
}

fn bound(rig: &Rig, request: FrozenRequest) -> Result<Decimal, Unboundable> {
    rig.adapter
        .bound(&rig.target.view(), &request, &price())
        .map(|bound| bound.amount.amount())
}

#[tokio::test]
async fn the_bound_counts_input_output_and_image_tokens() {
    let rig = Rig::openai("gpt-6-luna").await;
    let small = bound(&rig, frozen(ir(json!({})), Some(100)));
    let large = bound(&rig, frozen(ir(json!({})), Some(100_000)));
    let (Ok(small), Ok(large)) = (small, large) else {
        panic!("a priced model has a bound");
    };
    assert!(large > small, "input tokens raise the bound");
    let image = format!("data:image/png;base64,{}", "A".repeat(8));
    let refused = bound(&rig, frozen(ir(json!({ "images": [image] })), Some(100))).unwrap_err();
    assert_eq!(
        (refused.unit, refused.reason),
        ("input_image_tokens", "price_missing"),
        "a model whose catalog entry prices no image tokens cannot be bounded for an image"
    );
    let many = bound(
        &rig,
        frozen(
            ir(json!({ "questions": { "q": { "type": "choice",
                "criteria": (0..200).map(|i| (format!("c{i}"), Value::Null)).collect::<serde_json::Map<_, _>>() } } })),
            Some(100),
        ),
    )
    .unwrap();
    assert!(many > small, "more options bound more output");
    assert_eq!(
        bound(&rig, frozen(ir(json!({})), None)).unwrap_err().reason,
        "missing_input",
        "an input that was not counted cannot be bounded"
    );
    let unknown = Rig::openai("no-such-model-anywhere").await;
    assert_eq!(
        bound(&unknown, frozen(ir(json!({})), Some(1)))
            .unwrap_err()
            .reason,
        "price_missing"
    );
}
