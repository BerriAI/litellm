//! OpenCode Go: the protocol of each model follows the catalog's `supported_endpoints` and each
//! protocol reaches its own path of the vendor root (reference `litellm/llms/opencode`, read
//! 2026-12-04).

use litellm_domain::cost::catalog::parse_document;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::spec::{KnownIds, ProviderSpec, SpecProtocol, ValidatedSpec};
use litellm_infra_providers_compat::validate::validate;
use litellm_ports::provider::{
    ChatProvider, MessagesProvider, Protocol, ProtocolSet, ResponsesProvider,
};
use litellm_protocol::{chat, messages, responses};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::json;

use super::p5_services::adapter;
use super::wire::{SECRET, Target, call};

const ID: &str = "opencode_go";
const CATALOG_PREFIX: &str = "opencode_go/";

fn spec_text() -> &'static str {
    BUILTIN_SPECS
        .iter()
        .find(|(spec, _)| *spec == ID)
        .map(|(_, text)| *text)
        .unwrap()
}

fn spec() -> ValidatedSpec {
    validate(
        ProviderSpec::from_toml(spec_text()).unwrap(),
        &KnownIds::default(),
        &["o200k_base"],
        builtin_registry(),
    )
    .unwrap()
}

fn only(protocol: Protocol) -> ProtocolSet {
    ProtocolSet::EMPTY.with(protocol)
}

#[test]
fn every_catalog_model_gets_the_protocol_its_supported_endpoint_names() {
    let bytes = std::fs::read(litellm_test_suite::catalog_path()).unwrap();
    let catalog = parse_document(&bytes).unwrap();
    let spec = spec();
    let mut checked = 0;
    for key in catalog.models() {
        let Some(model) = key.strip_prefix(CATALOG_PREFIX) else {
            continue;
        };
        let endpoints = &catalog.entry(key).unwrap().capabilities.supported_endpoints;
        let expected = match endpoints.first().map(String::as_str) {
            Some("/v1/messages") => only(Protocol::Messages),
            Some("/v1/responses") => only(Protocol::Responses),
            Some("/v1beta/models") => ProtocolSet::EMPTY,
            Some("/v1/chat/completions") | None => only(Protocol::Chat),
            Some(other) => panic!("{key}: unknown endpoint {other}"),
        };
        assert_eq!(spec.endpoints_for(model), expected, "{key}");
        checked += 1;
    }
    assert!(checked > 20, "{checked}");
}

#[test]
fn a_model_the_catalog_does_not_list_takes_the_chat_protocol() {
    assert_eq!(
        spec().endpoints_for("an-unlisted-model"),
        only(Protocol::Chat)
    );
}

#[tokio::test]
async fn a_generate_content_model_is_refused_before_anything_is_sent() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({})));
    let target = Target::new(ID, &server.base_url(), "gemini-4-argon");
    let view = target.view();
    let adapter = adapter(spec_text());
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: chat::Request = serde_json::from_value(
        json!({"model": "client-name", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .unwrap();
    let error = adapter
        .chat(call(request, &view, &creds, &span))
        .await
        .err()
        .expect("the call fails");
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn chat_messages_and_responses_each_reach_their_own_path_under_the_bearer_key() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "id": "c1", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        }),
    ));
    server.queue(Reply::json(
        200,
        &json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn", "stop_sequence": null,
            "usage": {"input_tokens": 3, "output_tokens": 2}
        }),
    ));
    server.queue(Reply::json(
        200,
        &json!({
            "id": "resp_1", "object": "response", "model": "m", "status": "completed",
            "output": [], "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}
        }),
    ));
    let adapter = adapter(spec_text());
    let span = tracing::Span::none();
    let bearer = format!("Bearer {SECRET}");

    let chat_target = Target::new(ID, &server.base_url(), "glm-5.3");
    let view = chat_target.view();
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Chat), &SecretValue::new(SECRET))
        .unwrap();
    let request: chat::Request = serde_json::from_value(
        json!({"model": "client-name", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .unwrap();
    adapter
        .chat(call(request, &view, &creds, &span))
        .await
        .unwrap();

    let messages_target = Target::new(ID, &server.base_url(), "qwen3.8-max");
    let view = messages_target.view();
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Messages), &SecretValue::new(SECRET))
        .unwrap();
    let request: messages::Request = serde_json::from_value(json!({
        "model": "client-name", "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    adapter
        .messages(call(request, &view, &creds, &span))
        .await
        .unwrap();

    let responses_target = Target::new(ID, &server.base_url(), "gpt-6-luna");
    let view = responses_target.view();
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Responses), &SecretValue::new(SECRET))
        .unwrap();
    let request: responses::Request =
        serde_json::from_value(json!({"model": "client-name", "input": "hi"})).unwrap();
    adapter
        .responses(call(request, &view, &creds, &span))
        .await
        .unwrap();

    let sent = server.requests();
    let paths: Vec<&str> = sent.iter().map(|request| request.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            "/openai/v1/chat/completions",
            "/anthropic/v1/messages",
            "/openai/v1/responses"
        ]
    );
    for request in &sent {
        assert_eq!(request.header("authorization"), Some(bearer.as_str()));
    }
    assert_eq!(sent[1].header("anthropic-version"), Some("2023-06-01"));
    assert!(sent[0].header("anthropic-version").is_none());
}

#[tokio::test]
async fn a_chat_model_asked_for_messages_is_refused_before_anything_is_sent() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({})));
    let target = Target::new(ID, &server.base_url(), "glm-5.3");
    let view = target.view();
    let adapter = adapter(spec_text());
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Messages), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: messages::Request = serde_json::from_value(json!({
        "model": "client-name", "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let error = adapter
        .messages(call(request, &view, &creds, &span))
        .await
        .err()
        .expect("the call fails");
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(server.requests().is_empty());
}
