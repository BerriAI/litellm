//! BigModel: the three endpoints of the vendor root, the rewrite of disabled thinking for a model
//! that cannot stop thinking, and the shape of a Responses answer (reference
//! `litellm/llms/bigmodel`, read 2026-12-04).

use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::spec::SpecProtocol;
use litellm_ports::provider::{
    MessagesProvider, ModelFlags, Outcome, ResponsesProvider, UnsupportedFlags, UpstreamError,
};
use litellm_protocol::{messages, responses};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::p5_services::adapter;
use super::wire::{SECRET, Target, call};

const ID: &str = "bigmodel";

const ALWAYS_ON: ModelFlags = ModelFlags {
    reasoning: true,
    thinking_always_on: true,
    adaptive_thinking: false,
    function_calling: true,
    response_schema: false,
    unsupported: NOTHING_UNSUPPORTED,
};

const SWITCHABLE: ModelFlags = ModelFlags {
    reasoning: true,
    thinking_always_on: false,
    adaptive_thinking: false,
    function_calling: true,
    response_schema: false,
    unsupported: NOTHING_UNSUPPORTED,
};

const NOTHING_UNSUPPORTED: UnsupportedFlags = UnsupportedFlags {
    reasoning: false,
    thinking_always_on: false,
    adaptive_thinking: false,
    function_calling: false,
    response_schema: false,
};

fn spec_text() -> &'static str {
    BUILTIN_SPECS
        .iter()
        .find(|(spec, _)| *spec == ID)
        .map(|(_, text)| *text)
        .unwrap()
}

fn messages_reply() -> Reply {
    Reply::json(
        200,
        &json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn", "stop_sequence": null,
            "usage": {"input_tokens": 3, "output_tokens": 2}
        }),
    )
}

async fn send_messages(flags: ModelFlags, extra: Value) -> RecordingServer {
    let server = RecordingServer::start().await.unwrap();
    server.queue(messages_reply());
    let mut target = Target::new(ID, &server.base_url(), "glm-5.3");
    target.flags = Some(flags);
    let view = target.view();
    let adapter = adapter(spec_text());
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Messages), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let mut body = json!({
        "model": "client-name", "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}]
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    let request: messages::Request = serde_json::from_value(body).unwrap();
    adapter
        .messages(call(request, &view, &creds, &span))
        .await
        .unwrap();
    server
}

#[tokio::test]
async fn messages_reach_the_anthropic_path_under_x_api_key_and_not_under_a_bearer_key() {
    let server = send_messages(SWITCHABLE, json!({})).await;
    let sent = server.requests();
    assert_eq!(sent[0].path, "/api/anthropic/v1/messages");
    assert_eq!(sent[0].header("x-api-key"), Some(SECRET));
    assert_eq!(sent[0].header("anthropic-version"), Some("2023-06-01"));
    assert!(sent[0].header("authorization").is_none());
}

#[tokio::test]
async fn messages_disabled_thinking_becomes_adaptive_at_the_lowest_effort_for_an_always_on_model() {
    let disabled = json!({"thinking": {"type": "disabled"}});
    let server = send_messages(ALWAYS_ON, disabled.clone()).await;
    let body = server.requests()[0].json();
    assert_eq!(body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(body["output_config"], json!({"effort": "low"}));

    let with_config =
        json!({"thinking": {"type": "disabled"}, "output_config": {"effort": "high"}});
    let server = send_messages(ALWAYS_ON, with_config).await;
    let body = server.requests()[0].json();
    assert_eq!(body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(body["output_config"], json!({"effort": "high"}));

    let server = send_messages(SWITCHABLE, disabled).await;
    let body = server.requests()[0].json();
    assert_eq!(body["thinking"], json!({"type": "disabled"}));
    assert!(body.get("output_config").is_none());
}

async fn send_responses_as(
    reply: Value,
    stream: bool,
) -> Result<(RecordingServer, Value), UpstreamError> {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &reply));
    let target = Target::new(ID, &server.base_url(), "glm-5.3");
    let view = target.view();
    let adapter = adapter(spec_text());
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Responses), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: responses::Request =
        serde_json::from_value(json!({"model": "client-name", "input": "hi", "stream": stream}))
            .unwrap();
    match adapter.responses(call(request, &view, &creds, &span)).await {
        Ok(Outcome::Complete(response, _)) => {
            Ok((server, serde_json::to_value(&response).unwrap()))
        }
        Ok(_) => panic!("expected a complete outcome"),
        Err(error) => Err(error),
    }
}

async fn send_responses(reply: Value) -> Result<(RecordingServer, Value), UpstreamErrorClass> {
    send_responses_as(reply, false)
        .await
        .map_err(|error| error.class)
}

#[tokio::test]
async fn a_responses_answer_with_object_content_is_read_with_list_content_and_a_usage_total() {
    let (server, response) = send_responses(json!({
        "id": "resp_1", "model": "glm-5.3", "status": "completed",
        "output": [
            {"type": "reasoning", "content": {"type": "reasoning_text", "text": "think"}},
            {"type": "message", "role": "assistant",
             "content": {"type": "output_text", "text": "hi"}}
        ],
        "usage": {"input_tokens": 3, "output_tokens": 4}
    }))
    .await
    .unwrap();
    let sent = server.requests();
    assert_eq!(sent[0].path, "/api/v1/responses");
    assert_eq!(
        sent[0].header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert!(sent[0].header("x-api-key").is_none());
    assert_eq!(response["output"][0]["summary"], json!([]));
    assert_eq!(
        response["output"][0]["content"],
        json!([{"type": "reasoning_text", "text": "think"}])
    );
    assert_eq!(
        response["output"][1]["content"],
        json!([{"type": "output_text", "text": "hi"}])
    );
    assert_eq!(response["usage"]["total_tokens"], 7);
}

#[tokio::test]
async fn a_responses_business_error_envelope_in_a_200_is_the_failure_its_code_names_and_never_a_success()
 {
    for (code, class, status, provider_code) in [
        (json!(1261), UpstreamErrorClass::ContextWindow, 400, "1261"),
        (
            json!("1301"),
            UpstreamErrorClass::ContentPolicy,
            400,
            "1301",
        ),
        (json!(1001), UpstreamErrorClass::Auth, 401, "1001"),
        (json!(1305), UpstreamErrorClass::RateLimited, 429, "1305"),
        (json!(503), UpstreamErrorClass::Overloaded, 503, "503"),
        (json!(9999), UpstreamErrorClass::Server, 500, "9999"),
    ] {
        let error = send_responses_as(json!({"success": false, "code": code, "msg": "no"}), false)
            .await
            .err()
            .expect("the call fails");
        assert_eq!(
            (
                error.class,
                error.status,
                error.provider_code.as_deref(),
                error.sent
            ),
            (class, Some(status), Some(provider_code), true),
            "{code}"
        );
    }
}

#[tokio::test]
async fn a_streamed_responses_request_answered_with_a_business_error_json_is_that_failure() {
    let error = send_responses_as(
        json!({"success": false, "code": 1305, "msg": "slow down"}),
        true,
    )
    .await
    .err()
    .expect("the call fails");
    assert_eq!(error.class, UpstreamErrorClass::RateLimited);
}

#[tokio::test]
async fn a_streamed_responses_request_answered_with_any_other_json_is_refused_not_read_as_events() {
    let error = send_responses_as(
        json!({"id": "resp_1", "model": "glm-5.3", "status": "completed", "output": []}),
        true,
    )
    .await
    .err()
    .expect("the call fails");
    assert_eq!(error.class, UpstreamErrorClass::Server);
    assert!(error.sent);
}
