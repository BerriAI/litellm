//! AssemblyAI LLM Gateway: a plain chat spec under the bearer key (reference
//! `litellm/llms/openai_like/providers.json`, read 2026-12-04). The vendor answer is shaped from
//! the OpenAI chat contract the reference's client speaks, not recorded.

use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::spec::SpecProtocol;
use litellm_ports::provider::ChatProvider;
use litellm_protocol::chat;
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::json;

use super::p5_services::adapter;
use super::wire::{SECRET, Target, call};

#[tokio::test]
async fn chat_reaches_the_gateway_chat_path_under_the_bearer_key() {
    let text = BUILTIN_SPECS
        .iter()
        .find(|(spec, _)| *spec == "assemblyai")
        .map(|(_, text)| *text)
        .unwrap();
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "id": "c1", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        }),
    ));
    let adapter = adapter(text);
    let target = Target::new(
        "assemblyai",
        &server.base_url(),
        "claude-sonnet-4-5-20250929",
    );
    let view = target.view();
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Chat), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: chat::Request = serde_json::from_value(
        json!({"model": "client-name", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .unwrap();
    adapter
        .chat(call(request, &view, &creds, &span))
        .await
        .unwrap();
    let sent = &server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/chat/completions")
    );
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(sent.json()["model"], "claude-sonnet-4-5-20250929");
}
