//! Messages and Responses calls served by a deployment whose adapter speaks chat only (design
//! §7.5, B3 and B5): the endpoint's request reaches the chat adapter as a chat request and the
//! chat answer comes back as the endpoint's own, whole and streamed, with the usage the chat
//! adapter reported settled as it is.
//!
//! D2 exception (plan E-T21-1 ruling): the upstream is the typed `ChatProvider` stub of `rig`,
//! whose chunks and usage the tests choose; it imitates no provider's bytes.

use litellm_app::bridge::BridgeError;
use litellm_app::error::AppError;
use litellm_app::inference::{
    CallEndpoint, CallResponse, ClientStream, MessagesEndpoint, ResponseBody, ResponsesEndpoint,
};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::controls::rules::GroupFlag;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::provider::UpstreamError;
use serde_json::{Value, json};

use super::rig::{Rig, STUB, STUB_RESPONSES, Scripted, closed_base, delta, finish, usage_chunk};
use super::stream::{all_frames, basis_of, quick, settled_operations, usage_of, written};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const GROUP: &str = "claude-ish";

fn messages_body(stream: bool, extra: Value) -> Value {
    let mut body = json!({
        "model": GROUP, "max_tokens": 64, "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().cloned().unwrap_or_default());
    body
}

fn responses_body(stream: bool, extra: Value) -> Value {
    let mut body = json!({
        "model": GROUP, "input": "hi", "max_output_tokens": 64, "stream": stream, "store": false,
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().cloned().unwrap_or_default());
    body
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
    rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
async fn a_deployment_that_needs_an_unserved_bridge_is_still_unavailable() {
    bounded(async {
        let mut rig = Rig::open("bridged_unserved", Setup::default()).await;
        let group = rig
            .group("responses-only", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(group, STUB_RESPONSES, closed_base(), PRICED_MODEL)
            .await;
        rig.publish().await;
        let body = json!({
            "model": "responses-only", "max_tokens": 9,
            "litellm": {"num_retries": 0, "disable_fallbacks": true},
            "messages": [{"role": "user", "content": "hi"}],
        });
        let error = messages(&rig, body)
            .await
            .expect_err("no bridge serves this");
        assert!(
            matches!(error, AppError::BridgeUnavailable { .. }),
            "{error:?}"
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
