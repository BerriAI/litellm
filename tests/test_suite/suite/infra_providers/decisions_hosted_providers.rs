//! Decisions for azure_ai, openrouter, perplexity, databricks, hosted_vllm and lm_studio (plan P9
//! Task 15b, design §8.23.3): the path and credential each one sends, the server root a base URL
//! is read as, what each takes of a request, and the Databricks and Azure routing. The upstream
//! is a recording server whose answers the tests write; the answer shape follows the reference
//! source `litellm/llms/base_llm/decisions/transformation.py` (SystemOne form) and
//! `litellm/llms/databricks/decisions/transformation.py`, not provider bytes. Real bytes are
//! `live::decisions_hosted_providers`, skipped without credentials.

use std::sync::{Arc, OnceLock};

use litellm_domain::decisions::ir::{IrAnswer, IrRequest};
use litellm_domain::decisions::systemone;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_azure_ai::AzureAiAdapter;
use litellm_infra_providers_compat::adapter::CompatAdapter;
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_ports::decisions::{DecisionsCall, DecisionsProvider};
use litellm_ports::provider::{ResolvedCredentials, UpstreamError};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::p5_services::deps;
use super::wire::{SECRET, Target, call};

const TOKENIZERS: [&str; 2] = litellm_infra_providers_openai::adapter::TOKENIZERS;

fn specs() -> &'static SpecSet {
    static SET: OnceLock<SpecSet> = OnceLock::new();
    SET.get_or_init(|| {
        SpecSet::builtin(&TOKENIZERS, &litellm_infra_providers_openai::QUIRKS).unwrap()
    })
}

fn provider(id: &str) -> CompatAdapter {
    CompatAdapter::new(deps(), Arc::clone(specs().get(id).unwrap())).unwrap()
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

fn answers() -> Value {
    json!({
        "model": "m",
        "answers": { "urgent": { "type": "noul", "noul": 0.25 } },
        "usage": { "input_tokens": 10, "output_tokens": 4 },
    })
}

fn answered() -> Reply {
    Reply::json(200, &answers())
}

struct Rig<P> {
    server: RecordingServer,
    target: Target,
    adapter: P,
}

impl Rig<CompatAdapter> {
    async fn new(id: &str, model: &str, base_suffix: &str) -> Rig<CompatAdapter> {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}{base_suffix}", server.base_url());
        Rig {
            target: Target::new(id, &base, model),
            server,
            adapter: provider(id),
        }
    }
}

impl Rig<AzureAiAdapter> {
    async fn azure(model: &str, base_suffix: &str) -> Rig<AzureAiAdapter> {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}{base_suffix}", server.base_url());
        Rig {
            target: Target::new("azure_ai", &base, model),
            server,
            adapter: AzureAiAdapter::new(&deps()).unwrap(),
        }
    }
}

impl<P: DecisionsProvider> Rig<P> {
    async fn decide(&self, credentials: &ResolvedCredentials) -> Result<(), UpstreamError> {
        let view = self.target.view();
        let span = tracing::Span::none();
        let (response, _) = self
            .adapter
            .decide(call(
                DecisionsCall { request: request() },
                &view,
                credentials,
                &span,
            ))
            .await?;
        assert!(matches!(response.answers[0], IrAnswer::Predicate { .. }));
        Ok(())
    }

    fn caps(&self) -> litellm_ports::decisions::DecisionsCaps {
        self.adapter.caps(&self.target.view())
    }
}

impl Rig<CompatAdapter> {
    fn credentials(&self) -> ResolvedCredentials {
        self.adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap()
    }
}

#[tokio::test]
async fn each_provider_sends_the_systemone_wire_at_its_declared_path_with_a_bearer_key() {
    for (id, suffix, path) in [
        ("openrouter", "", "/alpha/decisions"),
        ("openrouter", "/v1", "/alpha/decisions"),
        ("perplexity", "", "/v1/decisions"),
        ("perplexity", "/v1", "/v1/decisions"),
        ("hosted_vllm", "", "/v1/systemone"),
        ("hosted_vllm", "/v1/", "/v1/systemone"),
        ("lm_studio", "", "/v1/systemone"),
        ("lm_studio", "/v1", "/v1/systemone"),
    ] {
        let rig = Rig::new(id, "any-model", suffix).await;
        rig.server.queue(answered());
        rig.decide(&rig.credentials()).await.unwrap();
        let sent = &rig.server.requests()[0];
        assert_eq!(
            (sent.method.as_str(), sent.path.as_str()),
            ("POST", path),
            "{id} {suffix:?}"
        );
        assert_eq!(
            sent.header("authorization"),
            Some(&*format!("Bearer {SECRET}")),
            "{id}: the credential is the declared one only"
        );
        assert_eq!(sent.json()["model"], "any-model", "{id}");
        assert_eq!(sent.json()["state"], "the ticket", "{id}");
    }
}

#[tokio::test]
async fn usage_is_the_upstream_report_and_an_unreadable_answer_is_a_typed_error() {
    for id in ["openrouter", "perplexity", "hosted_vllm", "lm_studio"] {
        let rig = Rig::new(id, "m", "").await;
        rig.server.queue(answered());
        let view = rig.target.view();
        let span = tracing::Span::none();
        let (_, usage) = rig
            .adapter
            .decide(call(
                DecisionsCall { request: request() },
                &view,
                &rig.credentials(),
                &span,
            ))
            .await
            .unwrap();
        assert_eq!((usage.input_uncached, usage.output_text), (10, 4), "{id}");
        assert_eq!(
            usage.usage_source,
            litellm_domain::usage::UsageSource::Upstream,
            "{id}"
        );

        let unreadable = Rig::new(id, "m", "").await;
        unreadable
            .server
            .queue(Reply::json(200, &json!({ "unexpected": true })));
        let error = unreadable
            .decide(&unreadable.credentials())
            .await
            .unwrap_err();
        assert!(
            matches!(
                error.class,
                UpstreamErrorClass::Server | UpstreamErrorClass::BadRequest
            ),
            "{id}: {:?}",
            error.class
        );
    }
}

#[tokio::test]
async fn openrouter_cost_quote_in_the_usage_is_not_read() {
    let rig = Rig::new("openrouter", "m", "").await;
    let mut body = answers();
    body["usage"]["cost"] = json!(123.0);
    rig.server.queue(Reply::json(200, &body));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let (_, usage) = rig
        .adapter
        .decide(call(
            DecisionsCall { request: request() },
            &view,
            &rig.credentials(),
            &span,
        ))
        .await
        .unwrap();
    assert_eq!(
        (usage.input_uncached, usage.output_text),
        (10, 4),
        "the amount is priced from the counts by the catalog"
    );
}

#[tokio::test]
async fn local_servers_need_no_key_and_take_images_without_a_limit() {
    for id in ["hosted_vllm", "lm_studio"] {
        let rig = Rig::new(id, "m", "").await;
        rig.server.queue(answered());
        rig.decide(&ResolvedCredentials::None).await.unwrap();
        assert_eq!(
            rig.server.requests()[0].header("authorization"),
            None,
            "{id}"
        );
        let images = rig
            .caps()
            .images
            .unwrap_or_else(|| panic!("{id} takes images"));
        assert_eq!(
            images,
            litellm_ports::decisions::ImageLimits::default(),
            "{id}"
        );
    }
    for id in ["openrouter", "perplexity", "databricks"] {
        let rig = Rig::new(id, "m", "").await;
        assert!(rig.caps().images.is_none(), "{id} takes no image");
    }
}

#[tokio::test]
async fn a_provider_that_needs_a_key_refuses_a_call_without_one_before_sending() {
    for id in ["openrouter", "perplexity", "databricks"] {
        let rig = Rig::new(id, "m", "").await;
        let error = rig.decide(&ResolvedCredentials::None).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::Auth, "{id}");
        assert!(!error.sent, "{id}");
        assert!(rig.server.requests().is_empty(), "{id}");
    }
}

#[test]
fn the_providers_serve_decisions() {
    for id in [
        "openrouter",
        "perplexity",
        "databricks",
        "hosted_vllm",
        "lm_studio",
    ] {
        assert!(provider(id).ports().families.decisions.is_some(), "{id}");
    }
}

fn databricks_answer() -> Reply {
    Reply::json(
        200,
        &json!({
            "response": {
                "model": "ai_decide",
                "answers": { "urgent": { "type": "noul", "probability": 0.25 } },
                "usage": { "input_tokens": 10, "output_tokens": 4 },
            }
        }),
    )
}

#[tokio::test]
async fn databricks_ai_decide_is_called_at_the_workspace_root_without_a_model_and_unwrapped() {
    for (suffix, path) in [
        ("/serving-endpoints", "/api/2.0/ai-functions/ai-decide"),
        ("/serving-endpoints/", "/api/2.0/ai-functions/ai-decide"),
        (
            "/proxy/serving-endpoints",
            "/proxy/api/2.0/ai-functions/ai-decide",
        ),
        ("", "/api/2.0/ai-functions/ai-decide"),
    ] {
        let rig = Rig::new("databricks", "ai_decide", suffix).await;
        rig.server.queue(databricks_answer());
        rig.decide(&rig.credentials()).await.unwrap();
        let sent = &rig.server.requests()[0];
        assert_eq!(sent.path, path, "{suffix:?}");
        assert_eq!(
            sent.header("authorization"),
            Some(&*format!("Bearer {SECRET}"))
        );
        assert!(
            sent.json().get("model").is_none(),
            "the body carries no model"
        );
        assert_eq!(sent.json()["state"], "the ticket");
    }
}

#[tokio::test]
async fn databricks_ai_decide_answer_renames_probability_to_noul() {
    let rig = Rig::new("databricks", "ai_decide", "/serving-endpoints").await;
    rig.server.queue(databricks_answer());
    let view = rig.target.view();
    let span = tracing::Span::none();
    let (response, usage) = rig
        .adapter
        .decide(call(
            DecisionsCall { request: request() },
            &view,
            &rig.credentials(),
            &span,
        ))
        .await
        .unwrap();
    let IrAnswer::Predicate { .. } = response.answers[0] else {
        panic!("a predicate answer");
    };
    assert_eq!((usage.input_uncached, usage.output_text), (10, 4));
}

#[tokio::test]
async fn databricks_serving_endpoint_is_called_below_the_base_with_its_model() {
    let rig = Rig::new(
        "databricks",
        "databricks-openjev-qwen35-4b",
        "/serving-endpoints",
    )
    .await;
    rig.server.queue(answered());
    rig.decide(&rig.credentials()).await.unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(
        sent.path,
        "/serving-endpoints/databricks-openjev-qwen35-4b/invocations"
    );
    assert_eq!(sent.json()["model"], "databricks-openjev-qwen35-4b");
}

#[tokio::test]
async fn databricks_model_that_cannot_be_one_path_segment_is_refused_before_sending() {
    for model in ["a/b", ".hidden", "x?y", "x#y", "has space", "..", ""] {
        let rig = Rig::new("databricks", model, "/serving-endpoints").await;
        let error = rig.decide(&rig.credentials()).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{model:?}");
        assert!(!error.sent, "{model:?}");
        assert!(rig.server.requests().is_empty(), "{model:?}");
    }
}

#[tokio::test]
async fn azure_ai_decisions_go_to_the_resource_root_whatever_route_the_base_ends_in() {
    for suffix in [
        "",
        "/",
        "/models",
        "/openai",
        "/openai/v1",
        "/v1",
        "/api/projects/proj",
        "/api/projects/proj/openai/v1",
        "/api/projects/proj/models",
    ] {
        let rig = Rig::azure("Microsoft-Decision-1", suffix).await;
        rig.server.queue(answered());
        let credentials = rig
            .adapter
            .credentials_for(&SecretValue::new(SECRET))
            .unwrap();
        rig.decide(&credentials).await.unwrap();
        let sent = &rig.server.requests()[0];
        assert_eq!(
            (sent.method.as_str(), sent.path.as_str()),
            ("POST", "/providers/microsoft/v1/systemone"),
            "{suffix:?}"
        );
        assert_eq!(sent.json()["model"], "Microsoft-Decision-1");
    }
    let nested = Rig::azure("Microsoft-Decision-1", "/resource/api/projects/p/openai").await;
    nested.server.queue(answered());
    let credentials = nested
        .adapter
        .credentials_for(&SecretValue::new(SECRET))
        .unwrap();
    nested.decide(&credentials).await.unwrap();
    assert_eq!(
        nested.server.requests()[0].path,
        "/resource/providers/microsoft/v1/systemone"
    );
}

#[tokio::test]
async fn azure_ai_key_is_a_bearer_on_a_host_that_is_not_an_azure_resource() {
    let rig = Rig::azure("Microsoft-Decision-1", "").await;
    rig.server.queue(answered());
    let credentials = rig
        .adapter
        .credentials_for(&SecretValue::new(SECRET))
        .unwrap();
    rig.decide(&credentials).await.unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(
        sent.header("authorization"),
        Some(&*format!("Bearer {SECRET}"))
    );
    assert_eq!(sent.header("api-key"), None);
}

#[tokio::test]
async fn azure_ai_serves_decisions_only_for_the_microsoft_decision_family() {
    for model in [
        "gpt-4o",
        "claude-sonnet-4",
        "mistral-large",
        "cohere-rerank-v3",
    ] {
        let rig = Rig::azure(model, "").await;
        let credentials = rig
            .adapter
            .credentials_for(&SecretValue::new(SECRET))
            .unwrap();
        let error = rig.decide(&credentials).await.unwrap_err();
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{model}");
        assert!(!error.sent, "{model}");
        assert!(rig.server.requests().is_empty(), "{model}");
    }
    let rig = Rig::azure("microsoft-decision-2", "").await;
    rig.server.queue(answered());
    let credentials = rig
        .adapter
        .credentials_for(&SecretValue::new(SECRET))
        .unwrap();
    rig.decide(&credentials).await.unwrap();
    assert!(
        rig.caps().images.is_none(),
        "azure ai decisions take no image"
    );
}

#[test]
fn azure_ai_ports_serve_decisions() {
    let ports = AzureAiAdapter::new(&deps()).unwrap().ports();
    assert!(ports.families.decisions.is_some());
}
