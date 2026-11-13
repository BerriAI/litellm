//! Task 20b: the endpoints an Azure AI Foundry deployment serves depending on its model family
//! (design section 7.4.2 E-P5T20-3). gpt-image takes the Azure OpenAI image wire below the
//! deployment, Responses goes to `/openai/v1` for the models Azure sells, rerank and OCR use the
//! provider routes. Wire facts come from the Microsoft pages for Responses and gpt-image, checked
//! 2026-11-12, and from third-party documents for rerank and OCR, doc examples, not recorded (live
//! register 37). Any other model family is refused before a byte is sent.

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::DeploymentParams;
use litellm_domain::usage::ServiceUnit;
use litellm_infra_providers_azure_ai::AzureAiAdapter;
use litellm_infra_providers_core::adapter::CompatDeps;
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{
    CostBoundProvider, FrozenBody, ImagesProvider, OcrProvider, Outcome, Protocol, Provider,
    RerankProvider, ResolvedCredentials, ResponsesProvider, Upload, UploadPart, UpstreamError,
};
use litellm_protocol::{images, ocr, rerank, responses};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::json;

use super::p5_services::{deps, frozen};
use super::wire::{SECRET, Target, call, price};

struct Rig {
    server: RecordingServer,
    adapter: AzureAiAdapter,
    creds: ResolvedCredentials,
}

impl Rig {
    async fn new() -> Rig {
        let deps: CompatDeps = deps();
        let adapter = AzureAiAdapter::new(&deps).unwrap();
        let creds = adapter.credentials_for(&SecretValue::new(SECRET)).unwrap();
        Rig {
            server: RecordingServer::start().await.unwrap(),
            adapter,
            creds,
        }
    }

    fn target(&self, model: &str, params: DeploymentParams) -> Target {
        let base = format!("{}/models", self.server.base_url());
        Target::owned("azure_ai", &base, model, None, params)
    }
}

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

fn provider_param(key: &str, value: &str) -> DeploymentParams {
    let mut params = DeploymentParams::default();
    params.provider.insert(key.to_owned(), value.to_owned());
    params
}

fn generate_request() -> images::GenerateRequest {
    serde_json::from_value(json!({"model": "client", "prompt": "a cat"})).unwrap()
}

fn edit_request() -> Upload<images::EditRequest> {
    Upload {
        fields: serde_json::from_value(json!({"model": "client", "prompt": "hat"})).unwrap(),
        files: vec![UploadPart {
            field: "image".to_owned(),
            filename: Some("a.png".to_owned()),
            content_type: Some("image/png".to_owned()),
            body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(b"PNG"))))
                .boxed(),
        }],
    }
}

fn one_image() -> Reply {
    Reply::json(200, &json!({"created": 1, "data": [{"b64_json": "aGk="}]}))
}

fn rerank_request() -> rerank::Request {
    serde_json::from_value(json!({"model": "client", "query": "q", "documents": ["a", "b"]}))
        .unwrap()
}

fn ocr_request() -> ocr::Request {
    serde_json::from_value(json!({
        "model": "client",
        "document": {"type": "document_url", "document_url": "data:application/pdf;base64,JVBERi0="}
    }))
    .unwrap()
}

fn responses_request() -> responses::Request {
    serde_json::from_value(json!({"model": "client", "input": "hi"})).unwrap()
}

fn plain_response() -> Reply {
    Reply::json(
        200,
        &json!({
            "id": "resp_1", "object": "response", "created_at": 1, "status": "completed",
            "model": "gpt-4o", "output": [],
            "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}
        }),
    )
}

#[tokio::test]
async fn gpt_image_calls_go_below_the_deployment_with_the_declared_version() {
    let rig = Rig::new().await;
    rig.server.queue(one_image());
    rig.server.queue(one_image());
    let target = rig.target("gpt-image-1", DeploymentParams::default());
    let view = target.view();
    let span = tracing::Span::none();
    rig.adapter
        .generate(call(generate_request(), &view, &rig.creds, &span))
        .await
        .unwrap();
    rig.adapter
        .edit(call(edit_request(), &view, &rig.creds, &span))
        .await
        .unwrap();
    let seen: Vec<(String, Option<String>)> = rig
        .server
        .requests()
        .iter()
        .map(|sent| (sent.path.clone(), sent.query.clone()))
        .collect();
    let version = format!(
        "api-version={}",
        litellm_infra_providers_azure_ai::DEFAULT_IMAGES_API_VERSION
    );
    assert_eq!(
        seen,
        [
            "/openai/deployments/gpt-image-1/images/generations",
            "/openai/deployments/gpt-image-1/images/edits"
        ]
        .map(|path| (path.to_owned(), Some(version.clone())))
    );
    assert_eq!(rig.server.requests()[0].json()["model"], "gpt-image-1");
}

#[tokio::test]
async fn the_deployment_names_its_own_images_api_version() {
    let rig = Rig::new().await;
    rig.server.queue(one_image());
    let target = rig.target(
        "gpt-image-1",
        provider_param("images_api_version", "2026-01-01"),
    );
    let view = target.view();
    let span = tracing::Span::none();
    rig.adapter
        .generate(call(generate_request(), &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(
        rig.server.requests()[0].query.as_deref(),
        Some("api-version=2026-01-01")
    );
}

#[tokio::test]
async fn image_models_outside_the_gpt_image_family_are_refused_unsent() {
    let rig = Rig::new().await;
    let span = tracing::Span::none();
    for model in ["flux-1.1-pro", "mai-image-1", "dall-e-3", "gpt-4o"] {
        let target = rig.target(model, DeploymentParams::default());
        let view = target.view();
        let generated = rig
            .adapter
            .generate(call(generate_request(), &view, &rig.creds, &span))
            .await;
        let edited = rig
            .adapter
            .edit(call(edit_request(), &view, &rig.creds, &span))
            .await;
        for result in [generated.err(), edited.err()] {
            let error = result.unwrap_or_else(|| panic!("{model} must be refused"));
            assert_eq!(
                unsent(&error),
                (UpstreamErrorClass::BadRequest, false),
                "{model}"
            );
        }
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn image_variations_are_refused_even_for_gpt_image() {
    let rig = Rig::new().await;
    let target = rig.target("gpt-image-1", DeploymentParams::default());
    let view = target.view();
    let span = tracing::Span::none();
    let upload = Upload {
        fields: serde_json::from_value::<images::VariationRequest>(json!({})).unwrap(),
        files: Vec::new(),
    };
    let error = rig
        .adapter
        .variation(call(upload, &view, &rig.creds, &span))
        .await
        .err()
        .unwrap();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn a_deployment_name_that_could_leave_the_deployment_path_is_refused() {
    let rig = Rig::new().await;
    let span = tracing::Span::none();
    for model in ["gpt-image-1/../../x", "gpt-image-1?x=1", "gpt-image-1#"] {
        let target = rig.target(model, DeploymentParams::default());
        let view = target.view();
        let error = rig
            .adapter
            .generate(call(generate_request(), &view, &rig.creds, &span))
            .await
            .err()
            .unwrap();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::Server, false),
            "{model}"
        );
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn rerank_goes_to_the_cohere_route_at_the_resource_root_and_bills_search_units() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({
            "id": "r-1",
            "results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}],
            "meta": {"billed_units": {"search_units": 2}}
        }),
    ));
    let target = rig.target("Cohere-rerank-v3.5", DeploymentParams::default());
    let view = target.view();
    let span = tracing::Span::none();
    let (response, usage) = rig
        .adapter
        .rerank(call(rerank_request(), &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(response.results.len(), 2);
    assert_eq!(
        usage
            .service
            .get(&ServiceUnit::RerankSearchUnits)
            .map(|quantity| quantity.value()),
        Some(Decimal::from(2))
    );
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/providers/cohere/v2/rerank");
    assert_eq!(sent.query, None);
    assert_eq!(sent.json()["model"], "Cohere-rerank-v3.5");
}

#[tokio::test]
async fn an_unreadable_rerank_unit_reports_nothing_so_the_call_settles_at_the_bound() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({"results": [{"index": 0, "relevance_score": 0.5}]}),
    ));
    let target = rig.target("cohere-rerank-v4.0-pro", DeploymentParams::default());
    let view = target.view();
    let span = tracing::Span::none();
    let (_, usage) = rig
        .adapter
        .rerank(call(rerank_request(), &view, &rig.creds, &span))
        .await
        .unwrap();
    assert!(!usage.service.contains_key(&ServiceUnit::RerankSearchUnits));
}

#[tokio::test]
async fn ocr_goes_to_the_mistral_route_and_bills_pages_processed() {
    let rig = Rig::new().await;
    rig.server.queue(Reply::json(
        200,
        &json!({
            "pages": [{"index": 0, "markdown": "a"}],
            "model": "mistral-document-ai-2505",
            "usage_info": {"pages_processed": 4, "doc_size_bytes": null}
        }),
    ));
    let target = rig.target("mistral-document-ai-2505", DeploymentParams::default());
    let view = target.view();
    let span = tracing::Span::none();
    let (_, usage) = rig
        .adapter
        .ocr(call(ocr_request(), &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(
        usage
            .service
            .get(&ServiceUnit::OcrPages)
            .map(|quantity| quantity.value()),
        Some(Decimal::from(4))
    );
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/providers/mistral/azure/ocr");
    assert_eq!(sent.json()["model"], "mistral-document-ai-2505");
}

#[tokio::test]
async fn rerank_and_ocr_refuse_every_other_model_family_unsent() {
    let rig = Rig::new().await;
    let span = tracing::Span::none();
    for model in [
        "claude-sonnet-4-5",
        "gpt-4o",
        "mistral-large",
        "cohere-command-a",
        "llama-3.3",
    ] {
        let target = rig.target(model, DeploymentParams::default());
        let view = target.view();
        let reranked = rig
            .adapter
            .rerank(call(rerank_request(), &view, &rig.creds, &span))
            .await
            .err()
            .unwrap();
        let read = rig
            .adapter
            .ocr(call(ocr_request(), &view, &rig.creds, &span))
            .await
            .err()
            .unwrap();
        for error in [reranked, read] {
            assert_eq!(
                unsent(&error),
                (UpstreamErrorClass::BadRequest, false),
                "{model}"
            );
        }
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn responses_for_a_model_azure_sells_goes_to_the_v1_surface() {
    let rig = Rig::new().await;
    for model in ["gpt-4o", "o3-mini", "gpt-5.1-codex", "codex-mini"] {
        rig.server.queue(plain_response());
        let target = rig.target(model, DeploymentParams::default());
        let view = target.view();
        let span = tracing::Span::none();
        let outcome = rig
            .adapter
            .responses(call(responses_request(), &view, &rig.creds, &span))
            .await
            .unwrap();
        assert!(matches!(outcome, Outcome::Complete(..)), "{model}");
    }
    let requests = rig.server.requests();
    assert_eq!(requests.len(), 4);
    for sent in &requests {
        assert_eq!(sent.path, "/openai/v1/responses");
        assert_eq!(sent.query.as_deref(), Some("api-version=preview"));
    }
    assert_eq!(requests[1].json()["model"], "o3-mini");
}

#[tokio::test]
async fn responses_refuse_models_azure_does_not_sell_unsent() {
    let rig = Rig::new().await;
    let span = tracing::Span::none();
    for model in [
        "claude-sonnet-4-5",
        "deepseek-r1",
        "gpt-oss-120b",
        "llama-3.3",
        "gpt-image-1",
    ] {
        let target = rig.target(model, DeploymentParams::default());
        let view = target.view();
        let error = rig
            .adapter
            .responses(call(responses_request(), &view, &rig.creds, &span))
            .await
            .err()
            .unwrap();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{model}"
        );
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn an_azure_ad_token_is_never_sent_to_a_host_outside_azure_by_the_family_endpoints() {
    let rig = Rig::new().await;
    let ad = ResolvedCredentials::AzureAd(SecretValue::new("tok"));
    let span = tracing::Span::none();
    let target = rig.target("gpt-image-1", DeploymentParams::default());
    let view = target.view();
    let error = rig
        .adapter
        .generate(call(generate_request(), &view, &ad, &span))
        .await
        .err()
        .unwrap();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    let target = rig.target("cohere-rerank-v3.5", DeploymentParams::default());
    let view = target.view();
    let error = rig
        .adapter
        .rerank(call(rerank_request(), &view, &ad, &span))
        .await
        .err()
        .unwrap();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn a_deployment_advertises_exactly_the_protocols_of_its_model_family() {
    let rig = Rig::new().await;
    let native = |model: &str| {
        let target = rig.target(model, DeploymentParams::default());
        let caps = rig.adapter.capabilities(&target.view());
        Protocol::ALL
            .into_iter()
            .filter(|p| caps.native.contains(*p))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        native("gpt-4o"),
        [Protocol::Chat, Protocol::Responses, Protocol::Embeddings]
    );
    assert_eq!(
        native("gpt-image-1"),
        [
            Protocol::Chat,
            Protocol::Embeddings,
            Protocol::ImageGeneration,
            Protocol::ImageEdit
        ]
    );
    assert_eq!(
        native("cohere-rerank-v3.5"),
        [Protocol::Chat, Protocol::Embeddings, Protocol::Rerank]
    );
    assert_eq!(
        native("mistral-document-ai-2505"),
        [Protocol::Chat, Protocol::Embeddings, Protocol::Ocr]
    );
    assert_eq!(native("claude-sonnet-4-5"), [Protocol::Messages]);
    assert_eq!(
        native("deepseek-r1"),
        [Protocol::Chat, Protocol::Embeddings]
    );
}

#[tokio::test]
async fn rerank_is_bounded_by_the_services_spec_not_by_the_chat_shape() {
    let rig = Rig::new().await;
    let rerank_target = rig.target("cohere-rerank-v3.5", DeploymentParams::default());
    let claude_target = rig.target("claude-sonnet-4-5", DeploymentParams::default());
    let request = frozen(FrozenBody::Media(MediaBody::Rerank(rerank_request())));
    let routed = rig.adapter.bound(&rerank_target.view(), &request, &price());
    let chat_shaped = rig.adapter.bound(&claude_target.view(), &request, &price());
    assert_ne!(routed.err(), chat_shaped.err());
}
