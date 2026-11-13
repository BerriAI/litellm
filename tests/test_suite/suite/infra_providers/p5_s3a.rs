//! Task 20a: the model-scoped OpenAI endpoints on an Azure OpenAI deployment go below
//! `/openai/deployments/{deployment}` with a required `api-version` (GA reference
//! https://learn.microsoft.com/en-us/azure/ai-foundry/openai/reference and
//! https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/dall-e, fetched 2026-11-12,
//! doc example, not recorded). Resource-scoped endpoints keep the `openai/v1` surface.

use std::collections::BTreeSet;

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::router::policy::DeploymentParams;
use litellm_infra_providers_openai::{Flavor, OpenAiFamilies};
use litellm_ports::passthrough::{FaultKind, UpstreamFault};
use litellm_ports::provider::{
    AudioProvider, Call, ClientHeaders, FilesProvider, ImagesProvider, ProviderResourceRef,
    ResolvedCredentials, Upload, UploadPart,
};
use litellm_ports::session::{RealtimeProvider, SessionOpen};
use litellm_protocol::{audio, images};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_test_suite::spans::EventCapture;
use litellm_util::secret::SecretValue;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::wire::{SECRET, ScriptedDialer, Target, call, header, openai_adapter};

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: OpenAiFamilies,
    creds: ResolvedCredentials,
}

impl Rig {
    async fn azure(model: &str, params: DeploymentParams) -> Rig {
        let server = RecordingServer::start().await.unwrap();
        let target = Target::owned("azure", &server.base_url(), model, None, params);
        Rig {
            server,
            target,
            adapter: openai_adapter(
                Flavor::Azure,
                ScriptedDialer::with(Err(UpstreamFault {
                    kind: FaultKind::Connect,
                    sent: false,
                })),
            ),
            creds: header("api-key", SECRET),
        }
    }
}

fn params(version: Option<&str>, client_versions: &[&str]) -> DeploymentParams {
    let mut params = DeploymentParams::default();
    if let Some(version) = version {
        params
            .provider
            .insert("api_version".to_owned(), version.to_owned());
    }
    params.client_api_versions = client_versions
        .iter()
        .map(|version| (*version).to_owned())
        .collect::<BTreeSet<_>>();
    params
}

fn part(field: &str, name: &str) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: Some(name.to_owned()),
        content_type: Some("application/octet-stream".to_owned()),
        body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(b"DATA"))))
            .boxed(),
    }
}

fn generate_request() -> images::GenerateRequest {
    serde_json::from_value(json!({"model": "client", "prompt": "a cat"})).unwrap()
}

fn one_image() -> Reply {
    Reply::json(200, &json!({"created": 1, "data": [{"b64_json": "aGk="}]}))
}

fn with_client_version<'a, R>(mut call: Call<'a, R>, version: &str) -> Call<'a, R> {
    call.client_headers = ClientHeaders {
        api_version: Some(version.to_owned()),
        anthropic_beta: None,
    };
    call
}

#[tokio::test]
async fn every_model_scoped_endpoint_goes_below_the_deployment_with_the_configured_version() {
    let rig = Rig::azure("my-image-deployment", params(Some("2025-04-01-preview"), &[])).await;
    rig.server.queue(one_image());
    rig.server.queue(one_image());
    rig.server.queue(Reply::json(200, &json!({"text": "hi"})));
    rig.server.queue(Reply::json(200, &json!({"text": "hi"})));
    rig.server.queue(Reply::bytes("audio/mpeg", b"ID3"));
    let view = rig.target.view();
    let span = tracing::Span::none();
    rig.adapter
        .generate(call(generate_request(), &view, &rig.creds, &span))
        .await
        .unwrap();
    let edit = Upload {
        fields: serde_json::from_value::<images::EditRequest>(
            json!({"model": "client", "prompt": "hat"}),
        )
        .unwrap(),
        files: vec![part("image", "a.png")],
    };
    rig.adapter
        .edit(call(edit, &view, &rig.creds, &span))
        .await
        .unwrap();
    let transcription = Upload {
        fields: serde_json::from_value::<audio::TranscriptionRequest>(json!({"model": "client"}))
            .unwrap(),
        files: vec![part("file", "a.wav")],
    };
    rig.adapter
        .transcribe(call(transcription, &view, &rig.creds, &span))
        .await
        .unwrap();
    let translation = Upload {
        fields: serde_json::from_value::<audio::TranslationRequest>(json!({"model": "client"}))
            .unwrap(),
        files: vec![part("file", "a.wav")],
    };
    rig.adapter
        .translate(call(translation, &view, &rig.creds, &span))
        .await
        .unwrap();
    let speech: audio::SpeechRequest =
        serde_json::from_value(json!({"model": "client", "input": "hi", "voice": "alloy"}))
            .unwrap();
    rig.adapter
        .speech(call(speech, &view, &rig.creds, &span))
        .await
        .unwrap();
    let requests = rig.server.requests();
    let seen: Vec<(String, Option<String>)> = requests
        .iter()
        .map(|sent| (sent.path.clone(), sent.query.clone()))
        .collect();
    let expected = [
        "/openai/deployments/my-image-deployment/images/generations",
        "/openai/deployments/my-image-deployment/images/edits",
        "/openai/deployments/my-image-deployment/audio/transcriptions",
        "/openai/deployments/my-image-deployment/audio/translations",
        "/openai/deployments/my-image-deployment/audio/speech",
    ]
    .map(|path| {
        (
            path.to_owned(),
            Some("api-version=2025-04-01-preview".to_owned()),
        )
    });
    assert_eq!(seen, expected);
    assert!(
        requests
            .iter()
            .all(|sent| sent.header("api-key") == Some(SECRET))
    );
}

#[tokio::test]
async fn a_deployment_without_a_version_uses_the_default_one() {
    let rig = Rig::azure("img", DeploymentParams::default()).await;
    rig.server.queue(one_image());
    let view = rig.target.view();
    let span = tracing::Span::none();
    rig.adapter
        .generate(call(generate_request(), &view, &rig.creds, &span))
        .await
        .unwrap();
    let default = litellm_infra_providers_openai::azure::DEFAULT_API_VERSION;
    assert_eq!(
        rig.server.requests()[0].query.as_deref(),
        Some(format!("api-version={default}").as_str())
    );
}

#[tokio::test]
async fn a_client_api_version_is_used_only_when_the_deployment_lists_it() {
    let events = EventCapture::install();
    let rig = Rig::azure("img", params(Some("2025-04-01-preview"), &["2024-10-21"])).await;
    rig.server.queue(one_image());
    rig.server.queue(one_image());
    let view = rig.target.view();
    let span = tracing::Span::none();
    rig.adapter
        .generate(with_client_version(
            call(generate_request(), &view, &rig.creds, &span),
            "2024-10-21",
        ))
        .await
        .unwrap();
    assert_eq!(
        rig.server.requests()[0].query.as_deref(),
        Some("api-version=2024-10-21")
    );
    assert!(
        events
            .with_message("azure_client_api_version_ignored")
            .is_empty()
    );
    rig.adapter
        .generate(with_client_version(
            call(generate_request(), &view, &rig.creds, &span),
            "2020-01-01",
        ))
        .await
        .unwrap();
    assert_eq!(
        rig.server.requests()[1].query.as_deref(),
        Some("api-version=2025-04-01-preview")
    );
    let traced = events.with_message("azure_client_api_version_ignored");
    assert_eq!(traced.len(), 1);
    assert_eq!(traced[0]["requested"], "\"2020-01-01\"");
}

#[tokio::test]
async fn an_ignored_client_api_version_is_escaped_and_bounded_in_the_trace() {
    let events = EventCapture::install();
    let rig = Rig::azure("img", params(Some("2025-04-01-preview"), &[])).await;
    rig.server.queue(one_image());
    rig.server.queue(one_image());
    let view = rig.target.view();
    let span = tracing::Span::none();
    for requested in ["2020\nforged=1".to_owned(), "9".repeat(500)] {
        rig.adapter
            .generate(with_client_version(
                call(generate_request(), &view, &rig.creds, &span),
                &requested,
            ))
            .await
            .unwrap();
    }
    let traced = events.with_message("azure_client_api_version_ignored");
    assert_eq!(traced[0]["requested"], "\"2020\\nforged=1\"");
    assert_eq!(traced[1]["requested"], format!("\"{}\"", "9".repeat(64)));
}

#[tokio::test]
async fn a_deployment_name_that_could_change_the_path_is_refused_before_any_request() {
    for name in ["../files", "a/b", "a?x=1", ""] {
        let rig = Rig::azure(name, DeploymentParams::default()).await;
        let view = rig.target.view();
        let span = tracing::Span::none();
        let refused = rig
            .adapter
            .generate(call(generate_request(), &view, &rig.creds, &span))
            .await
            .err()
            .unwrap();
        assert!(!refused.sent, "{name}");
        assert!(rig.server.requests().is_empty(), "{name}");
    }
}

#[tokio::test]
async fn resource_scoped_endpoints_stay_on_the_v1_surface() {
    let rig = Rig::azure("img", params(Some("preview"), &[])).await;
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "file-1", "object": "file", "bytes": 1, "created_at": 1,
            "filename": "a", "purpose": "batch"}),
    ));
    let view = rig.target.view();
    FilesProvider::get_on(
        &rig.adapter,
        &view,
        &rig.creds,
        &ProviderResourceRef::new("file-1"),
    )
    .await
    .unwrap();
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/openai/v1/files/file-1");
    assert_eq!(sent.query.as_deref(), Some("api-version=preview"));
}

#[tokio::test]
async fn an_azure_ad_token_is_never_sent_to_a_host_outside_azure() {
    let rig = Rig::azure("img", DeploymentParams::default()).await;
    let ad = ResolvedCredentials::AzureAd(SecretValue::new("tok"));
    let view = rig.target.view();
    let span = tracing::Span::none();
    let generated = rig
        .adapter
        .generate(call(generate_request(), &view, &ad, &span))
        .await
        .err()
        .unwrap();
    assert!(!generated.sent);
    let files = FilesProvider::get_on(
        &rig.adapter,
        &view,
        &ad,
        &ProviderResourceRef::new("file-1"),
    )
    .await
    .err()
    .unwrap();
    assert!(!files.sent);
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn an_azure_ad_token_is_never_dialed_to_a_host_outside_azure() {
    let target = Target::new("azure", "https://gateway.internal", "rt");
    let dialer = ScriptedDialer::with(Err(UpstreamFault {
        kind: FaultKind::Connect,
        sent: false,
    }));
    let adapter = openai_adapter(Flavor::Azure, dialer.clone());
    let ad = ResolvedCredentials::AzureAd(SecretValue::new("tok"));
    let view = target.view();
    let open = SessionOpen {
        query: Vec::new(),
        max_response_output_tokens: None,
        cancel: CancellationToken::new(),
    };
    assert!(adapter.connect(&view, &ad, open).await.is_err());
    assert!(dialer.dialed().is_empty());
}
