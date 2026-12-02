//! Codestral FIM text completion (`text-completion-codestral`): the endpoint answers a
//! chat-shaped body for a completion, which the spec's hook reads as completion text. The upstream
//! is `RecordingServer`, a local server whose replies these tests write (the shapes follow the
//! reference gateway's handler, read 2026-12-02, not recorded).

use futures_util::StreamExt;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::UsageSource;
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::spec::{Family, ProviderSpec, SpecProtocol};
use litellm_ports::provider::{CompletionProvider, Outcome, StreamItem, UpstreamError};
use litellm_protocol::completions;
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::p5_services::adapter;
use super::wire::{SECRET, Target, call};

const ID: &str = "text-completion-codestral";

fn spec_text() -> &'static str {
    BUILTIN_SPECS
        .iter()
        .find(|(id, _)| *id == ID)
        .map(|(_, text)| *text)
        .unwrap()
}

fn fim_reply(choice: Value) -> Reply {
    Reply::json(
        200,
        &json!({
            "id": "fim-1", "object": "chat.completion", "created": 1700000000, "model": "codestral-latest",
            "choices": [choice],
            "usage": {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11}
        }),
    )
}

fn request(extra: Value) -> completions::Request {
    let mut body = json!({"model": "client-name", "prompt": "def f():"});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    serde_json::from_value(body).unwrap()
}

async fn complete(
    server: &RecordingServer,
    extra: Value,
) -> Result<Outcome<completions::Response, completions::Chunk>, UpstreamError> {
    let base = format!("{}/v1", server.base_url());
    let target = Target::new(ID, &base, "codestral-latest");
    let view = target.view();
    let adapter = adapter(spec_text());
    let creds = adapter
        .credentials_for(
            Some(SpecProtocol::TextCompletion),
            &SecretValue::new(SECRET),
        )
        .unwrap();
    let span = tracing::Span::none();
    adapter
        .complete(call(request(extra), &view, &creds, &span))
        .await
}

#[test]
fn the_spec_is_a_builtin_quirks_spec_served_by_its_own_hook() {
    let spec = ProviderSpec::from_toml(spec_text()).unwrap();
    assert_eq!(spec.family, Family::CompatQuirks);
    assert_eq!(spec.quirks.as_deref(), Some(ID));
    assert!(builtin_registry().contains_key(ID));
}

#[tokio::test]
async fn the_request_goes_to_the_fim_path_with_the_seed_under_the_name_the_vendor_reads() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(fim_reply(
        json!({"index": 0, "message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}),
    ));
    complete(
        &server,
        json!({"suffix": "return 1", "max_tokens": 9, "seed": 4, "temperature": 0.2, "stop": ["\n"]}),
    )
    .await
    .unwrap();
    let sent = server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/v1/fim/completions")
    );
    assert_eq!(
        sent[0].header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    let body = sent[0].json();
    assert_eq!(body["model"], "codestral-latest");
    assert_eq!(body["prompt"], "def f():");
    assert_eq!(body["suffix"], "return 1");
    assert_eq!(body["max_tokens"], 9);
    assert_eq!(body["random_seed"], 4);
    assert!(body.get("seed").is_none());
}

#[tokio::test]
async fn a_chat_shaped_answer_is_the_text_of_the_completion() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(fim_reply(json!({
        "index": 0,
        "message": {"role": "assistant", "content": "\n    assert is_odd(1)", "tool_calls": null},
        "finish_reason": "length",
        "logprobs": null
    })));
    let Outcome::Complete(response, usage) = complete(&server, json!({})).await.unwrap() else {
        panic!("a complete answer was expected");
    };
    assert_eq!(response.object, "text_completion");
    assert_eq!(response.choices.len(), 1);
    assert_eq!(response.choices[0].text, "\n    assert is_odd(1)");
    assert_eq!(response.choices[0].index, 0);
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    assert_eq!(usage.input_uncached, 7);
    assert_eq!(usage.output_text, 4);
}

#[tokio::test]
async fn an_answer_already_shaped_as_text_is_left_alone() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "id": "c1", "object": "text_completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        }),
    ));
    let Outcome::Complete(response, _) = complete(&server, json!({})).await.unwrap() else {
        panic!("a complete answer was expected");
    };
    assert_eq!(response.choices[0].text, "ok");
}

#[tokio::test]
async fn content_that_is_not_text_fails_closed() {
    for choice in [
        json!({"index": 0, "message": {"role": "assistant", "content": ["a"]}, "finish_reason": "stop"}),
        json!({"index": 0, "message": {"role": "assistant", "content": 7}, "finish_reason": "stop"}),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(fim_reply(choice.clone()));
        let error = complete(&server, json!({})).await.err().unwrap();
        assert_eq!(error.class, UpstreamErrorClass::Server, "{choice}");
        assert!(error.sent);
    }
}

#[tokio::test]
async fn a_streamed_delta_is_the_text_of_the_chunk() {
    let server = RecordingServer::start().await.unwrap();
    let chunk = |delta: Value, finish: Value| {
        json!({
            "id": "fim-1", "object": "chat.completion.chunk", "created": 1, "model": "codestral-latest",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
        })
        .to_string()
    };
    server.queue(Reply::sse(&[
        &chunk(json!({"role": "assistant", "content": ""}), Value::Null),
        &chunk(json!({"content": "return "}), Value::Null),
        &chunk(json!({"content": "1"}), Value::Null),
        &chunk(json!({}), json!("stop")),
        "[DONE]",
    ]));
    let Outcome::Stream(stream) = complete(&server, json!({"stream": true})).await.unwrap() else {
        panic!("a stream was expected");
    };
    let text: String = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .filter_map(|item| match item.unwrap() {
            StreamItem::Event(chunk) => Some(chunk),
            StreamItem::Usage(_) => None,
        })
        .flat_map(|chunk| chunk.choices.into_iter().map(|choice| choice.text))
        .collect();
    assert_eq!(text, "return 1");
}

#[tokio::test]
async fn parameters_the_endpoint_does_not_take_are_refused_before_anything_is_sent() {
    for extra in [
        json!({"n": 2}),
        json!({"best_of": 2}),
        json!({"logprobs": 1}),
    ] {
        let server = RecordingServer::start().await.unwrap();
        let error = complete(&server, extra.clone()).await.err().unwrap();
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{extra}");
        assert!(server.requests().is_empty(), "{extra}");
    }
}
