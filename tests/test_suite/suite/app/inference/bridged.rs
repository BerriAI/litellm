//! Calls served by a deployment whose adapter does not speak the endpoint's protocol but another
//! of chat, messages and responses (design §7.5.2): B1 and B2 (chat), B3 and B4 (messages), B5
//! and B6 (responses), B7a to B7c (completions) and B9a to B9c (interactions). The endpoint's
//! request reaches the adapter in the adapter's protocol and the answer comes back as the
//! endpoint's own, whole and streamed, with the usage the adapter reported settled as it is.
//!
//! D2 exception (plan E-T21-1 ruling): the upstreams are the typed `ChatProvider`,
//! `MessagesProvider` and `ResponsesProvider` stubs of `rig`, whose chunks and usage the tests
//! choose; they imitate no provider's bytes.

use std::sync::atomic::Ordering;

use litellm_app::bridge::BridgeError;
use litellm_app::error::AppError;
use litellm_app::inference::{
    CallEndpoint, CallResponse, ChatEndpoint, ClientStream, CompletionsEndpoint,
    InteractionsEndpoint, MessagesEndpoint, ResponseBody, ResponsesEndpoint,
};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::controls::rules::GroupFlag;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::provider::UpstreamError;
use serde_json::{Value, json};

use super::gemini_native::{messages_answer, responses_answer};
use super::rig::{
    Rig, STUB, STUB_MESSAGES, STUB_RESPONSES, Scripted, closed_base, delta, finish, usage_chunk,
};
use super::stream::{all_frames, basis_of, quick, settled_operations, usage_of, written};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const GROUP: &str = "claude-ish";

/// A priced chat model whose catalog row lists no structured output, so that a JSON-schema answer
/// reaches a messages deployment as one forced tool call (§7.5.3 B1).
const SCHEMALESS_MODEL: &str = "anthropic.claude-v2:1";

fn with_extra(mut body: Value, extra: Value) -> Value {
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().cloned().unwrap_or_default());
    body
}

fn messages_body(stream: bool, extra: Value) -> Value {
    let body = json!({
        "model": GROUP, "max_tokens": 64, "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
    });
    with_extra(body, extra)
}

fn responses_body(stream: bool, extra: Value) -> Value {
    let body = json!({
        "model": GROUP, "input": "hi", "max_output_tokens": 64, "stream": stream, "store": false,
    });
    with_extra(body, extra)
}

fn chat_body(stream: bool, extra: Value) -> Value {
    let body = json!({
        "model": GROUP, "max_tokens": 64, "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
    });
    with_extra(body, extra)
}

async fn chat(rig: &Rig, body: Value) -> Result<CallResponse<ChatEndpoint>, AppError> {
    rig.pipeline::<ChatEndpoint>()
        .run(rig.inbound(body, &[]))
        .await
}

/// The text of the chat chunks' first choice deltas.
fn chat_text(chunks: &[Value]) -> String {
    chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect()
}

/// The JSON of the one request the stub received.
fn only_sent<T: serde::Serialize>(seen: &std::sync::Mutex<Vec<T>>) -> Value {
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1, "one upstream call");
    serde_json::to_value(&seen[0]).unwrap()
}

async fn messages(rig: &Rig, body: Value) -> Result<CallResponse<MessagesEndpoint>, AppError> {
    rig.pipeline::<MessagesEndpoint>()
        .run(rig.inbound(body, &[]))
        .await
}

async fn responses(rig: &Rig, body: Value) -> Result<CallResponse<ResponsesEndpoint>, AppError> {
    rig.pipeline::<ResponsesEndpoint>()
        .run(rig.inbound(body, &[]))
        .await
}

fn complete_json<E: CallEndpoint>(body: ResponseBody<E>) -> Value {
    match body {
        ResponseBody::Complete(response) => serde_json::to_value(response).unwrap(),
        ResponseBody::Stream(_) => panic!("a complete response was expected"),
    }
}

fn stream_of<E: CallEndpoint>(body: ResponseBody<E>) -> ClientStream {
    match body {
        ResponseBody::Stream(stream) => stream,
        ResponseBody::Complete(_) => panic!("a stream was expected"),
    }
}

fn payloads(frames: &[String]) -> Vec<Value> {
    frames
        .iter()
        .flat_map(|frame| frame.lines())
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str(data).ok())
        .collect()
}

fn event_names(frames: &[String]) -> Vec<String> {
    frames
        .iter()
        .flat_map(|frame| frame.lines())
        .filter_map(|line| line.strip_prefix("event: "))
        .map(str::to_owned)
        .collect()
}

fn reported() -> Usage {
    Usage {
        input_uncached: 11,
        output_text: 5,
        usage_source: UsageSource::Upstream,
        ..Usage::estimated()
    }
}

fn answer_with_usage_chunk(usage: &Usage) -> Vec<Scripted> {
    vec![
        delta(json!({"role": "assistant", "content": ""})),
        delta(json!({"content": "hello"})),
        finish(),
        usage_chunk(usage.input_uncached, usage.output_text),
        Scripted::Usage(usage.clone()),
    ]
}

fn answer_with_usage_out_of_band(usage: &Usage) -> Vec<Scripted> {
    vec![
        delta(json!({"role": "assistant", "content": ""})),
        delta(json!({"content": "hello"})),
        finish(),
        Scripted::Usage(usage.clone()),
    ]
}

fn overloaded() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Overloaded,
        status: Some(529),
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

async fn open(case: &str) -> Rig {
    open_on(case, STUB, PRICED_MODEL).await
}

/// A rig whose group `GROUP` has one deployment of `model` on the stub `provider`.
async fn open_on(case: &str, provider: &str, model: &str) -> Rig {
    let mut rig = Rig::open(case, Setup::default()).await;
    let group = rig
        .group(
            GROUP,
            ModelGroupKind::Exact,
            quick(|routing| {
                routing.flags.insert(GroupFlag::ClientDropParams);
            }),
        )
        .await;
    rig.deployment(group, provider, closed_base(), model).await;
    rig.publish().await;
    rig
}

fn assert_ledger_usage(rig: &Rig, expected: &Usage) {
    let items = written(rig);
    assert_eq!(items.len(), 1);
    let settled = usage_of(&items[0]);
    assert_eq!(
        (settled.input_uncached, settled.output_text),
        (expected.input_uncached, expected.output_text),
        "the ledger settles what the chat adapter reported"
    );
}

#[tokio::test]
async fn messages_through_a_chat_deployment_is_answered_as_a_message() {
    bounded(async {
        let rig = open("bridged_messages_complete").await;
        let response = messages(&rig, messages_body(false, json!({"temperature": 0.5})))
            .await
            .unwrap();
        let body = complete_json(response.body);
        assert_eq!(body["type"], "message", "{body}");
        assert_eq!(body["role"], "assistant", "{body}");
        assert_eq!(body["content"][0]["type"], "text", "{body}");
        assert_eq!(body["content"][0]["text"], "original", "{body}");
        assert_eq!(body["stop_reason"], "end_turn", "{body}");
        let seen = rig.stub.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1, "one chat call");
        assert_eq!(seen[0].max_tokens, Some(64));
        assert_eq!(seen[0].temperature, Some(0.5));
        assert_eq!(seen[0].messages.len(), 1);
        assert_eq!(seen[0].messages[0].role, "user");
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &rig.stub.usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn messages_stream_through_a_chat_deployment_keeps_the_events_and_the_usage() {
    bounded(async {
        let rig = open("bridged_messages_stream").await;
        let usage = reported();
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(answer_with_usage_chunk(&usage));
        let response = messages(&rig, messages_body(true, json!({})))
            .await
            .unwrap();
        let frames = all_frames(stream_of(response.body)).await;
        let names = event_names(&frames);
        assert_eq!(
            names.first().map(String::as_str),
            Some("message_start"),
            "{frames:?}"
        );
        assert_eq!(
            names.last().map(String::as_str),
            Some("message_stop"),
            "{frames:?}"
        );
        assert!(
            !frames.iter().any(|frame| frame.contains("[DONE]")),
            "{frames:?}"
        );
        let events = payloads(&frames);
        let text: String = events
            .iter()
            .filter_map(|event| event["delta"]["text"].as_str())
            .collect();
        assert_eq!(text, "hello");
        let delta = events
            .iter()
            .find(|event| event["type"] == "message_delta")
            .unwrap_or_else(|| panic!("no message_delta: {frames:?}"));
        assert_eq!(delta["delta"]["stop_reason"], "end_turn", "{delta}");
        assert_eq!(delta["usage"]["output_tokens"], 5, "{delta}");
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_bridged_stream_gets_the_usage_an_upstream_reports_out_of_band() {
    bounded(async {
        let rig = open("bridged_messages_out_of_band").await;
        let usage = reported();
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(answer_with_usage_out_of_band(&usage));
        let response = messages(&rig, messages_body(true, json!({})))
            .await
            .unwrap();
        let frames = all_frames(stream_of(response.body)).await;
        let events = payloads(&frames);
        let delta = events
            .iter()
            .find(|event| event["type"] == "message_delta")
            .unwrap_or_else(|| panic!("no message_delta: {frames:?}"));
        assert_eq!(
            delta["usage"]["output_tokens"], 5,
            "the client's figure is the ledger's: {delta}"
        );
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_cut_bridged_stream_ends_with_the_endpoints_error_and_settles_partial() {
    bounded(async {
        let rig = open("bridged_messages_cut").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            delta(json!({"content": "hello world"})),
            Scripted::Fail(overloaded()),
        ]);
        let response = messages(&rig, messages_body(true, json!({})))
            .await
            .unwrap();
        let frames = all_frames(stream_of(response.body)).await;
        let names = event_names(&frames);
        assert_eq!(
            names.last().map(String::as_str),
            Some("error"),
            "{frames:?}"
        );
        assert!(
            !names.iter().any(|name| name == "message_stop"),
            "{frames:?}"
        );
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(items.len(), 1);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_request_the_bridge_refuses_is_the_clients_error_and_nothing_is_sent() {
    bounded(async {
        let rig = open("bridged_messages_refused").await;
        let body = messages_body(false, json!({"top_k": 5, "litellm": {"drop_params": false}}));
        let error = messages(&rig, body).await.expect_err("the bridge refuses top_k");
        assert!(
            matches!(&error, AppError::Bridge(BridgeError::Unsupported { field }) if field == "top_k"),
            "{error:?}"
        );
        assert_eq!(rig.stub.seen.lock().unwrap().len(), 0, "nothing reached the upstream");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_upstream_failure_of_a_bridged_call_is_an_upstream_error() {
    bounded(async {
        let rig = open("bridged_messages_failure").await;
        *rig.stub.fail.lock().unwrap() = Some(overloaded());
        let error = messages(&rig, messages_body(false, json!({})))
            .await
            .expect_err("the upstream failed");
        assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn responses_through_a_chat_deployment_is_answered_as_a_response() {
    bounded(async {
        let rig = open("bridged_responses_complete").await;
        let response = responses(&rig, responses_body(false, json!({})))
            .await
            .unwrap();
        let body = complete_json(response.body);
        assert_eq!(body["object"], "response", "{body}");
        assert_eq!(body["status"], "completed", "{body}");
        assert_eq!(body["output"][0]["type"], "message", "{body}");
        assert_eq!(
            body["output"][0]["content"][0]["text"], "original",
            "{body}"
        );
        let seen = rig.stub.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1, "one chat call");
        assert_eq!(seen[0].messages[0].role, "user");
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &rig.stub.usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn responses_stream_through_a_chat_deployment_keeps_the_events_and_the_usage() {
    bounded(async {
        let rig = open("bridged_responses_stream").await;
        let usage = reported();
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(answer_with_usage_out_of_band(&usage));
        let response = responses(&rig, responses_body(true, json!({})))
            .await
            .unwrap();
        let frames = all_frames(stream_of(response.body)).await;
        let names = event_names(&frames);
        assert_eq!(
            names.first().map(String::as_str),
            Some("response.created"),
            "{frames:?}"
        );
        assert_eq!(
            names.last().map(String::as_str),
            Some("response.completed"),
            "{frames:?}"
        );
        let events = payloads(&frames);
        let text: String = events
            .iter()
            .filter(|event| event["type"] == "response.output_text.delta")
            .filter_map(|event| event["delta"].as_str())
            .collect();
        assert_eq!(text, "hello");
        let completed = events
            .iter()
            .find(|event| event["type"] == "response.completed")
            .unwrap_or_else(|| panic!("no response.completed: {frames:?}"));
        assert_eq!(
            completed["response"]["usage"]["output_tokens"], 5,
            "the client's figure is the ledger's: {completed}"
        );
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_responses_request_the_bridge_refuses_is_the_clients_error() {
    bounded(async {
        let rig = open("bridged_responses_refused").await;
        let body = responses_body(
            false,
            json!({
                "input": [{"role": "critic", "content": "hi"}],
                "litellm": {"drop_params": false},
            }),
        );
        let error = responses(&rig, body)
            .await
            .expect_err("the bridge refuses the role");
        assert!(matches!(&error, AppError::Bridge(_)), "{error:?}");
        assert_eq!(rig.stub.seen.lock().unwrap().len(), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn messages_through_a_responses_deployment_is_answered_whole_and_streamed() {
    bounded(async {
        let rig = open_on("bridged_messages_responses", STUB_RESPONSES, PRICED_MODEL).await;
        let response = messages(&rig, messages_body(false, json!({})))
            .await
            .unwrap();
        let body = complete_json(response.body);
        assert_eq!(body["type"], "message", "{body}");
        assert_eq!(body["content"][0]["text"], "hello", "{body}");
        assert_eq!(body["stop_reason"], "end_turn", "{body}");
        let sent = only_sent(&rig.stub_responses.seen);
        assert_eq!(sent["max_output_tokens"], 64, "{sent}");
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &rig.stub_responses.usage);

        let usage = reported();
        rig.stub_responses
            .script(responses_answer("streamed", &usage));
        let response = messages(&rig, messages_body(true, json!({})))
            .await
            .unwrap();
        let frames = all_frames(stream_of(response.body)).await;
        let names = event_names(&frames);
        assert_eq!(
            names.first().map(String::as_str),
            Some("message_start"),
            "{frames:?}"
        );
        assert_eq!(
            names.last().map(String::as_str),
            Some("message_stop"),
            "{frames:?}"
        );
        let events = payloads(&frames);
        let text: String = events
            .iter()
            .filter_map(|event| event["delta"]["text"].as_str())
            .collect();
        assert_eq!(text, "streamed", "{frames:?}");
        let delta = events
            .iter()
            .find(|event| event["type"] == "message_delta")
            .unwrap_or_else(|| panic!("no message_delta: {frames:?}"));
        assert_eq!(delta["usage"]["output_tokens"], 5, "{delta}");
        settled_operations(&rig, 2).await;
        let items = written(&rig);
        assert_eq!(items.len(), 2, "one settlement per call");
        let settled = usage_of(&items[1]);
        assert_eq!(
            (settled.input_uncached, settled.output_text),
            (usage.input_uncached, usage.output_text)
        );
        rig.close().await;
    })
    .await;
}

fn tool_history() -> Value {
    json!([
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "call|1", "name": "weather", "input": {}}
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call|1", "content": "sunny"}
        ]}
    ])
}

#[tokio::test]
async fn a_tool_call_id_survives_a_bridged_round_trip_unchanged() {
    bounded(async {
        let rig = open("bridged_tool_ids").await;
        let history = json!({"messages": tool_history()});
        let first = messages(&rig, messages_body(true, history.clone()))
            .await
            .unwrap();
        all_frames(stream_of(first.body)).await;
        let sent = rig.stub.seen.lock().unwrap().clone();
        let upstream_id =
            serde_json::to_value(&sent[0].messages[1]).unwrap()["tool_calls"][0]["id"]
                .as_str()
                .unwrap()
                .to_owned();
        assert_eq!(
            upstream_id, "call|1",
            "the chat request keeps the client id"
        );
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            delta(json!({"tool_calls": [{
                "index": 0, "id": upstream_id, "type": "function",
                "function": {"name": "weather", "arguments": "{}"}
            }]})),
            finish(),
            Scripted::Usage(reported()),
        ]);
        let second = messages(&rig, messages_body(true, history)).await.unwrap();
        let frames = all_frames(stream_of(second.body)).await;
        let started = payloads(&frames)
            .into_iter()
            .find(|event| event["content_block"]["type"] == "tool_use")
            .unwrap_or_else(|| panic!("no tool_use block: {frames:?}"));
        assert_eq!(started["content_block"]["id"], "call|1", "{started}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn lossy_fields_are_counted_once_per_bridged_request() {
    bounded(async {
        let rig = open("bridged_lossy_counted").await;
        let body = messages_body(false, json!({"cache_control": {"type": "ephemeral"}}));
        messages(&rig, body).await.unwrap();
        let text = rig.metrics.render();
        assert!(
            text.contains(r#"litellm_bridge_lossy_total{bridge="b3",field="cache_control"} 1"#),
            "{text}"
        );
        settled_operations(&rig, 1).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn exact_bridges_do_not_count() {
    bounded(async {
        let rig = open("bridged_exact_not_counted").await;
        messages(&rig, messages_body(false, json!({"temperature": 0.5})))
            .await
            .unwrap();
        let text = rig.metrics.render();
        assert!(!text.contains("litellm_bridge_lossy_total{"), "{text}");
        settled_operations(&rig, 1).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn chat_stream_through_a_messages_deployment_is_chunked_and_settles_the_reported_usage() {
    bounded(async {
        let rig = open_on("bridged_chat_messages_stream", STUB_MESSAGES, PRICED_MODEL).await;
        let usage = reported();
        rig.stub_messages
            .scripts
            .lock()
            .unwrap()
            .push_back(messages_answer("hello", &usage));
        let body = chat_body(
            true,
            json!({
                "stream_options": {"include_usage": true},
                "stop": ["a", "b", "c", "d", "e"],
            }),
        );
        let response = chat(&rig, body).await.unwrap();
        let frames = all_frames(stream_of(response.body)).await;
        let chunks = payloads(&frames);
        assert_eq!(chat_text(&chunks), "hello", "{frames:?}");
        assert!(
            frames.iter().any(|frame| frame.contains("[DONE]")),
            "{frames:?}"
        );
        let finish = chunks
            .iter()
            .find_map(|chunk| chunk["choices"][0]["finish_reason"].as_str());
        assert_eq!(finish, Some("stop"), "{frames:?}");
        let closing = chunks
            .iter()
            .find(|chunk| chunk["usage"].is_object())
            .unwrap_or_else(|| panic!("no usage chunk: {frames:?}"));
        assert_eq!(closing["usage"]["completion_tokens"], 5, "{closing}");
        let sent = only_sent(&rig.stub_messages.seen);
        assert_eq!(sent["max_tokens"], 64, "{sent}");
        assert_eq!(sent["stream"], true, "{sent}");
        assert_eq!(sent["messages"][0]["role"], "user", "{sent}");
        assert_eq!(
            sent["stop_sequences"].as_array().map(Vec::len),
            Some(4),
            "{sent}"
        );
        let text = rig.metrics.render();
        assert!(
            text.contains(r#"litellm_bridge_lossy_total{bridge="b1",field="stop"} 1"#),
            "{text}"
        );
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &usage);
        rig.close().await;
    })
    .await;
}

/// A messages stream whose one tool call is the forced JSON-schema tool of B1.
fn forced_json_answer(arguments: &str, usage: &Usage) -> Vec<Scripted> {
    vec![
        Scripted::Chunk(json!({
            "type": "message_start",
            "message": {"id": "msg_up", "type": "message", "role": "assistant", "model": "claude",
                        "content": [], "stop_reason": null,
                        "usage": {"input_tokens": 11, "output_tokens": 1}},
        })),
        Scripted::Chunk(json!({
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "tool_use", "id": "toolu_1",
                              "name": litellm_app::bridge::b1::RESPONSE_FORMAT_TOOL, "input": {}},
        })),
        Scripted::Chunk(json!({
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": arguments},
        })),
        Scripted::Chunk(json!({"type": "content_block_stop", "index": 0})),
        Scripted::Chunk(json!({
            "type": "message_delta", "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 5},
        })),
        Scripted::Chunk(json!({"type": "message_stop"})),
        Scripted::Usage(usage.clone()),
    ]
}

#[tokio::test]
async fn a_json_schema_answer_through_a_messages_deployment_comes_back_as_content() {
    bounded(async {
        let rig = open_on("bridged_chat_json_answer", STUB_MESSAGES, SCHEMALESS_MODEL).await;
        let answer = r#"{"city":"Paris"}"#;
        rig.stub_messages
            .scripts
            .lock()
            .unwrap()
            .push_back(forced_json_answer(answer, &reported()));
        let body = chat_body(
            true,
            json!({"response_format": {"type": "json_schema", "json_schema": {
                "name": "place",
                "schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }}}),
        );
        let response = chat(&rig, body).await.unwrap();
        let frames = all_frames(stream_of(response.body)).await;
        let sent = only_sent(&rig.stub_messages.seen);
        assert_eq!(
            sent["tool_choice"]["name"],
            litellm_app::bridge::b1::RESPONSE_FORMAT_TOOL,
            "the schema goes as the forced tool: {sent}"
        );
        let chunks = payloads(&frames);
        assert_eq!(chat_text(&chunks), answer, "{frames:?}");
        assert!(
            !chunks
                .iter()
                .any(|chunk| chunk["choices"][0]["delta"]["tool_calls"].is_array()),
            "the forced tool is not a tool call for the client: {frames:?}"
        );
        let finish = chunks
            .iter()
            .find_map(|chunk| chunk["choices"][0]["finish_reason"].as_str());
        assert_eq!(finish, Some("stop"), "{frames:?}");
        settled_operations(&rig, 1).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_chat_request_the_messages_bridge_refuses_is_the_clients_error_and_nothing_is_sent() {
    bounded(async {
        let rig = open_on("bridged_chat_messages_refused", STUB_MESSAGES, PRICED_MODEL).await;
        let error = chat(&rig, chat_body(true, json!({"n": 2})))
            .await
            .expect_err("a messages target has one choice");
        assert!(
            matches!(&error, AppError::Bridge(BridgeError::NGreaterThanOne)),
            "{error:?}"
        );
        assert_eq!(rig.stub_messages.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn chat_through_a_responses_deployment_is_answered_as_a_completion() {
    bounded(async {
        let rig = open_on("bridged_chat_responses", STUB_RESPONSES, PRICED_MODEL).await;
        let response = chat(&rig, chat_body(false, json!({}))).await.unwrap();
        let body = complete_json(response.body);
        assert_eq!(body["object"], "chat.completion", "{body}");
        assert_eq!(body["choices"][0]["message"]["role"], "assistant", "{body}");
        assert_eq!(body["choices"][0]["message"]["content"], "hello", "{body}");
        assert_eq!(body["choices"][0]["finish_reason"], "stop", "{body}");
        let sent = only_sent(&rig.stub_responses.seen);
        assert_eq!(sent["max_output_tokens"], 64, "{sent}");
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &rig.stub_responses.usage);

        let usage = reported();
        rig.stub_responses
            .script(responses_answer("streamed", &usage));
        let body = chat_body(true, json!({"stream_options": {"include_usage": true}}));
        let response = chat(&rig, body).await.unwrap();
        let frames = all_frames(stream_of(response.body)).await;
        let chunks = payloads(&frames);
        assert_eq!(chat_text(&chunks), "streamed", "{frames:?}");
        let closing = chunks
            .iter()
            .find(|chunk| chunk["usage"].is_object())
            .unwrap_or_else(|| panic!("no usage chunk: {frames:?}"));
        assert_eq!(closing["usage"]["completion_tokens"], 5, "{closing}");
        settled_operations(&rig, 2).await;
        let items = written(&rig);
        assert_eq!(items.len(), 2, "one settlement per call");
        let settled = usage_of(&items[1]);
        assert_eq!(
            (settled.input_uncached, settled.output_text),
            (usage.input_uncached, usage.output_text)
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn responses_stream_through_a_messages_deployment_keeps_the_events_and_the_usage() {
    bounded(async {
        let rig = open_on("bridged_responses_messages", STUB_MESSAGES, PRICED_MODEL).await;
        let usage = reported();
        rig.stub_messages
            .scripts
            .lock()
            .unwrap()
            .push_back(messages_answer("hello", &usage));
        let body = responses_body(true, json!({"truncation": "auto"}));
        let response = responses(&rig, body).await.unwrap();
        let frames = all_frames(stream_of(response.body)).await;
        let names = event_names(&frames);
        assert_eq!(
            names.first().map(String::as_str),
            Some("response.created"),
            "{frames:?}"
        );
        assert_eq!(
            names.last().map(String::as_str),
            Some("response.completed"),
            "{frames:?}"
        );
        let events = payloads(&frames);
        let text: String = events
            .iter()
            .filter(|event| event["type"] == "response.output_text.delta")
            .filter_map(|event| event["delta"].as_str())
            .collect();
        assert_eq!(text, "hello", "{frames:?}");
        let completed = events
            .iter()
            .find(|event| event["type"] == "response.completed")
            .unwrap_or_else(|| panic!("no response.completed: {frames:?}"));
        assert_eq!(
            completed["response"]["usage"]["output_tokens"], 5,
            "{completed}"
        );
        let sent = only_sent(&rig.stub_messages.seen);
        assert_eq!(sent["max_tokens"], 64, "{sent}");
        assert_eq!(sent["messages"][0]["role"], "user", "{sent}");
        let text = rig.metrics.render();
        assert!(
            text.contains(r#"litellm_bridge_lossy_total{bridge="b6",field="truncation"} 1"#),
            "{text}"
        );
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &usage);
        rig.close().await;
    })
    .await;
}

async fn completions(
    rig: &Rig,
    body: Value,
) -> Result<CallResponse<CompletionsEndpoint>, AppError> {
    rig.pipeline::<CompletionsEndpoint>()
        .run(rig.inbound(body, &[]))
        .await
}

#[tokio::test]
async fn completions_stream_through_a_messages_deployment_is_chunked_and_settles_the_reported_usage()
 {
    bounded(async {
        let rig = open_on("bridged_completions_messages", STUB_MESSAGES, PRICED_MODEL).await;
        let usage = reported();
        rig.stub_messages
            .scripts
            .lock()
            .unwrap()
            .push_back(messages_answer("hello", &usage));
        let body = json!({"model": GROUP, "prompt": "hi", "max_tokens": 64, "stream": true});
        let response = completions(&rig, body).await.unwrap();
        let frames = all_frames(stream_of(response.body)).await;
        let text: String = payloads(&frames)
            .iter()
            .filter_map(|chunk| chunk["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(text, "hello", "{frames:?}");
        assert!(
            frames.iter().any(|frame| frame.contains("[DONE]")),
            "{frames:?}"
        );
        let sent = only_sent(&rig.stub_messages.seen);
        assert_eq!(sent["max_tokens"], 64, "{sent}");
        assert_eq!(sent["messages"][0]["role"], "user", "{sent}");
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_array_prompt_through_a_responses_deployment_makes_one_call_per_prompt() {
    bounded(async {
        let rig = open_on(
            "bridged_completions_responses",
            STUB_RESPONSES,
            PRICED_MODEL,
        )
        .await;
        let body = json!({"model": GROUP, "prompt": ["a", "b"], "max_tokens": 64});
        let response = completions(&rig, body).await.unwrap();
        let body = complete_json(response.body);
        assert_eq!(body["object"], "text_completion", "{body}");
        let choices = body["choices"].as_array().cloned().unwrap_or_default();
        let answered: Vec<(Value, Value)> = choices
            .iter()
            .map(|choice| (choice["index"].clone(), choice["text"].clone()))
            .collect();
        assert_eq!(
            answered,
            [(json!(0), json!("hello")), (json!(1), json!("hello"))],
            "{body}"
        );
        let sent = rig.stub_responses.requests();
        assert_eq!(sent.len(), 2, "one responses call per prompt");
        assert_eq!(sent[0].max_output_tokens, Some(64));
        assert_eq!(
            written(&rig).len(),
            3,
            "the root that calls nothing and one operation per part settle"
        );
        rig.close().await;
    })
    .await;
}

fn interaction_body(stream: bool, extra: Value) -> Value {
    with_extra(
        json!({"model": GROUP, "input": "hi", "stream": stream}),
        extra,
    )
}

async fn interactions(
    rig: &Rig,
    body: Value,
) -> Result<CallResponse<InteractionsEndpoint>, AppError> {
    rig.pipeline::<InteractionsEndpoint>()
        .run(rig.inbound(body, &[]))
        .await
}

#[tokio::test]
async fn an_interaction_through_a_chat_deployment_is_answered_as_an_interaction() {
    bounded(async {
        let rig = open("bridged_interactions_chat").await;
        let response = interactions(&rig, interaction_body(false, json!({})))
            .await
            .unwrap();
        let body = complete_json(response.body);
        assert_eq!(body["object"], "interaction", "{body}");
        assert_eq!(body["status"], "completed", "{body}");
        assert_eq!(body["outputs"][0]["type"], "text", "{body}");
        assert_eq!(body["outputs"][0]["text"], "original", "{body}");
        let sent = only_sent(&rig.stub.seen);
        assert_eq!(sent["messages"][0]["role"], "user", "{sent}");
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &rig.stub.usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_interaction_stream_through_a_messages_deployment_keeps_the_steps_and_the_usage() {
    bounded(async {
        let rig = open_on("bridged_interactions_messages", STUB_MESSAGES, PRICED_MODEL).await;
        let usage = reported();
        rig.stub_messages
            .scripts
            .lock()
            .unwrap()
            .push_back(messages_answer("hello", &usage));
        let body = interaction_body(
            true,
            json!({"generation_config": {"max_output_tokens": 64}}),
        );
        let response = interactions(&rig, body).await.unwrap();
        let frames = all_frames(stream_of(response.body)).await;
        let events = payloads(&frames);
        let text: String = events
            .iter()
            .filter(|event| event["event_type"] == "step.delta")
            .filter_map(|event| event["delta"]["text"].as_str())
            .collect();
        assert_eq!(text, "hello", "{frames:?}");
        let completed = events
            .iter()
            .find(|event| event["event_type"] == "interaction.completed")
            .unwrap_or_else(|| panic!("no interaction.completed: {frames:?}"));
        assert_eq!(completed["status"], "completed", "{completed}");
        let sent = only_sent(&rig.stub_messages.seen);
        assert_eq!(sent["max_tokens"], 64, "{sent}");
        assert_eq!(sent["stream"], true, "{sent}");
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_interaction_through_a_responses_deployment_is_answered_as_an_interaction() {
    bounded(async {
        let rig = open_on(
            "bridged_interactions_responses",
            STUB_RESPONSES,
            PRICED_MODEL,
        )
        .await;
        let response = interactions(&rig, interaction_body(false, json!({})))
            .await
            .unwrap();
        let body = complete_json(response.body);
        assert_eq!(body["status"], "completed", "{body}");
        assert_eq!(body["outputs"][0]["text"], "hello", "{body}");
        assert_eq!(rig.stub_responses.requests().len(), 1);
        settled_operations(&rig, 1).await;
        assert_ledger_usage(&rig, &rig.stub_responses.usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_interaction_the_bridge_refuses_is_the_clients_error_and_nothing_is_sent() {
    bounded(async {
        let rig = open("bridged_interactions_refused").await;
        let body = interaction_body(
            false,
            json!({"response_modalities": ["image"], "litellm": {"drop_params": false}}),
        );
        let error = interactions(&rig, body)
            .await
            .expect_err("a chat target answers text only");
        assert!(
            matches!(&error, AppError::Bridge(BridgeError::Unsupported { field }) if field == "response_modalities"),
            "{error:?}"
        );
        assert_eq!(rig.stub.seen.lock().unwrap().len(), 0, "nothing reached the upstream");
        rig.close().await;
    })
    .await;
}
