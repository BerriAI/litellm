//! Response and stream direction of B1 to B5 (§7.5.3, §7.5.5, plan Task 40, D18).
//!
//! Every upstream body below is built from the official field lists of the provider documents
//! (Anthropic Messages https://docs.anthropic.com/en/api/messages and its streaming page,
//! OpenAI chat https://platform.openai.com/docs/api-reference/chat and Responses
//! https://platform.openai.com/docs/api-reference/responses, checked 2026-11-07), labelled
//! "doc example, not recorded". The `recorded_*` cases at the end read the recorded samples
//! under `fixtures/replay/bridges/<bridge>/<row>/` and skip in `local` mode while they are
//! missing (E-LIVE-1, registered in `docs/superpowers/live-acceptance-register.md`).

use futures_util::{Stream, StreamExt, stream};
use litellm_app::bridge::b1::JsonAnswer;
use litellm_app::bridge::b7::{IdRestore, ReplyCx, ResponseError, StreamFault, Streamed};
use litellm_app::bridge::{
    BridgeError, EffortTable, Fidelity, LossyReport, ModelCaps, b1, b2, b3, b4, b5,
};
use litellm_domain::router::policy::UnsupportedPolicy::{self, Drop, Reject};
use litellm_protocol::{chat, messages, responses};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::{cx, has, json as to_json, parse};

const CREATED: u64 = 1_700_000_000;
const SECRET: &str = "sk-live-0123456789 at 10.1.2.3 prompt text";

fn with_cx<T>(
    policy: UnsupportedPolicy,
    ids: &IdRestore,
    run: impl FnOnce(&ReplyCx<'_>) -> T,
) -> T {
    let table = EffortTable::default();
    let bridge = cx(&table, ModelCaps::default(), policy);
    run(&ReplyCx {
        bridge: &bridge,
        ids,
        created: CREATED,
        reasoning_requested: true,
        json_answer: JsonAnswer::default(),
    })
}

fn none() -> IdRestore {
    IdRestore::default()
}

fn unsupported(field: &str) -> ResponseError {
    ResponseError::Bridge(BridgeError::Unsupported {
        field: field.to_owned(),
    })
}

fn feed<T: DeserializeOwned>(events: Vec<Value>) -> impl Stream<Item = Result<T, StreamFault>> {
    stream::iter(events.into_iter().map(|event| Ok(parse::<T>(event))))
}

struct Outcome<T> {
    events: Vec<T>,
    report: Option<LossyReport>,
    fault: Option<StreamFault>,
}

async fn collect<T>(items: impl Stream<Item = Result<Streamed<T>, StreamFault>>) -> Outcome<T> {
    let items: Vec<_> = items.collect().await;
    let mut outcome = Outcome {
        events: Vec::new(),
        report: None,
        fault: None,
    };
    for item in items {
        match item {
            Ok(Streamed::Event(event)) => outcome.events.push(event),
            Ok(Streamed::Lossy(report)) => {
                assert!(outcome.report.replace(report).is_none(), "two reports");
            }
            Err(fault) => {
                assert!(outcome.fault.replace(fault).is_none(), "two faults");
            }
        }
    }
    outcome
}

impl<T: serde::Serialize> Outcome<T> {
    fn json(&self) -> Vec<Value> {
        self.events.iter().map(to_json).collect()
    }

    fn report(&self) -> &LossyReport {
        self.report.as_ref().unwrap()
    }
}

fn kinds(events: &[Value]) -> Vec<String> {
    events
        .iter()
        .map(|event| event["type"].as_str().unwrap_or("?").to_owned())
        .collect()
}

fn chunk_texts(events: &[Value], pointer: &str) -> String {
    events
        .iter()
        .filter_map(|chunk| chunk.pointer(pointer).and_then(Value::as_str))
        .collect()
}

fn typed_texts(events: &[Value], kind: &str, field: &str) -> String {
    events
        .iter()
        .filter(|event| event["type"] == kind)
        .filter_map(|event| event[field].as_str())
        .collect()
}

fn delta_values(events: &[Value], key: &str) -> Vec<Value> {
    events
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"].get(key).cloned())
        .collect()
}

fn assert_clean(fault: StreamFault, events: &[Value], name: &str) {
    let text = format!("{fault} {}", Value::Array(events.to_vec()));
    assert!(
        !text.contains("sk-live") && !text.contains("10.1.2.3") && !text.contains("prompt text"),
        "{name}: {text}"
    );
}

// doc example, not recorded (Anthropic Messages response object).
fn anthropic_response(content: Value, stop: &str, usage: Value) -> messages::Response {
    parse(json!({
        "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": content,
        "stop_reason": stop,
        "stop_sequence": null,
        "usage": usage,
    }))
}

fn simple_usage() -> Value {
    json!({"input_tokens": 1, "output_tokens": 1})
}

#[test]
fn b1_response_maps_thinking_text_tool_and_usage() {
    let src = anthropic_response(
        json!([
            {"type": "thinking", "thinking": "Let me think.", "signature": "EqQBCgIYAhIM"},
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "toolu_01A09q90qw90lq917835lq9", "name": "get_weather",
             "input": {"city": "SF"}}
        ]),
        "tool_use",
        json!({"input_tokens": 25, "cache_read_input_tokens": 10,
               "cache_creation_input_tokens": 5, "output_tokens": 40}),
    );
    let (out, report) = with_cx(Reject, &none(), |cx| {
        b1::response(src, cx, JsonAnswer::default())
    })
    .unwrap();
    let body = to_json(&out);
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], "Checking.");
    assert_eq!(message["reasoning_content"], "Let me think.");
    assert_eq!(message["thinking_blocks"][0]["signature"], "EqQBCgIYAhIM");
    assert_eq!(message["thinking_blocks"][0]["thinking"], "Let me think.");
    assert_eq!(
        message["tool_calls"][0]["id"],
        "toolu_01A09q90qw90lq917835lq9"
    );
    assert_eq!(message["tool_calls"][0]["function"]["name"], "get_weather");
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(body["created"], CREATED);
    assert_eq!(body["usage"]["prompt_tokens"], 40);
    assert_eq!(body["usage"]["completion_tokens"], 40);
    assert_eq!(body["usage"]["total_tokens"], 80);
    assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 10);
    assert!(has(
        &report,
        "usage.cache_creation_input_tokens",
        Fidelity::Lossy
    ));
    assert!(report.dropped().next().is_none());
}

#[test]
fn b1_stop_reason_rows() {
    for (stop, finish, lossy) in [
        ("end_turn", "stop", false),
        ("max_tokens", "length", false),
        ("tool_use", "tool_calls", false),
        ("refusal", "content_filter", false),
        ("stop_sequence", "stop", false),
        ("pause_turn", "stop", true),
    ] {
        let src = anthropic_response(json!([{"type": "text", "text": "x"}]), stop, simple_usage());
        let (out, report) = with_cx(Reject, &none(), |cx| {
            b1::response(src, cx, JsonAnswer::default())
        })
        .unwrap();
        assert_eq!(
            to_json(&out)["choices"][0]["finish_reason"],
            finish,
            "{stop}"
        );
        assert_eq!(
            has(&report, "stop_reason", Fidelity::Lossy),
            lossy,
            "{stop}"
        );
    }
}

#[test]
fn b1_stop_sequence_value_is_reported_lost() {
    let mut src = anthropic_response(
        json!([{"type": "text", "text": "x"}]),
        "stop_sequence",
        simple_usage(),
    );
    src.stop_sequence = litellm_protocol::Nullable::Value("END".to_owned());
    let (_, report) = with_cx(Reject, &none(), |cx| {
        b1::response(src, cx, JsonAnswer::default())
    })
    .unwrap();
    assert!(has(&report, "stop_sequence", Fidelity::Lossy));
}

fn schema_request() -> chat::Request {
    parse(json!({
        "model": "group",
        "messages": [{"role": "user", "content": "weather?"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "w",
            "schema": {"type": "object", "properties": {"t": {"type": "number"}}}}}
    }))
}

fn forced_json_answer(src: &chat::Request) -> JsonAnswer {
    let table = EffortTable::default();
    let bridge = cx(&table, ModelCaps::default(), Reject);
    let (sent, report) = b1::request(src, &bridge).unwrap();
    assert!(has(&report, "response_format", Fidelity::Lossy));
    JsonAnswer::of(src, &sent)
}

#[test]
fn b1_forced_json_tool_is_restored_as_content() {
    let answer = forced_json_answer(&schema_request());
    assert_ne!(answer, JsonAnswer::default());
    let reply = anthropic_response(
        json!([{"type": "tool_use", "id": "toolu_1", "name": b1::RESPONSE_FORMAT_TOOL, "input": {"t": 21}}]),
        "tool_use",
        simple_usage(),
    );
    let (out, report) = with_cx(Reject, &none(), |cx| b1::response(reply, cx, answer)).unwrap();
    let body = to_json(&out);
    let message = &body["choices"][0]["message"];
    let content: Value = serde_json::from_str(message["content"].as_str().unwrap()).unwrap();
    assert_eq!(content, json!({"t": 21}));
    assert!(message.get("tool_calls").is_none());
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert!(has(&report, "response_format", Fidelity::Lossy));
}

#[test]
fn b1_client_tool_named_like_the_forced_tool_stays_a_tool_call() {
    let src: chat::Request =
        parse(json!({"model": "g", "messages": [{"role": "user", "content": "x"}]}));
    let table = EffortTable::default();
    let bridge = cx(&table, ModelCaps::default(), Reject);
    let (sent, _) = b1::request(&src, &bridge).unwrap();
    let answer = JsonAnswer::of(&src, &sent);
    let reply = anthropic_response(
        json!([{"type": "tool_use", "id": "toolu_1", "name": b1::RESPONSE_FORMAT_TOOL, "input": {}}]),
        "tool_use",
        simple_usage(),
    );
    let (out, _) = with_cx(Reject, &none(), |cx| b1::response(reply, cx, answer)).unwrap();
    let body = to_json(&out);
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        b1::RESPONSE_FORMAT_TOOL
    );
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
}

fn rewritten_sent_id() -> String {
    let src: chat::Request = parse(json!({
        "model": "group",
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call|1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call|1", "content": "ok"}
        ]
    }));
    let table = EffortTable::default();
    let bridge = cx(&table, ModelCaps::default(), Reject);
    let (sent, _) = b1::request(&src, &bridge).unwrap();
    to_json(&sent)["messages"][1]["content"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[test]
fn b1_rewritten_tool_id_is_restored_and_others_pass() {
    let sent_id = rewritten_sent_id();
    assert_ne!(sent_id, "call|1");
    assert!(
        sent_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    );
    let ids = IdRestore::new(["call|1"]).unwrap();
    let reply = anthropic_response(
        json!([
            {"type": "tool_use", "id": sent_id, "name": "f", "input": {}},
            {"type": "tool_use", "id": "toolu_fresh", "name": "g", "input": {}}
        ]),
        "tool_use",
        simple_usage(),
    );
    let (out, _) = with_cx(Reject, &ids, |cx| {
        b1::response(reply, cx, JsonAnswer::default())
    })
    .unwrap();
    let body = to_json(&out);
    let calls = &body["choices"][0]["message"]["tool_calls"];
    assert_eq!(calls[0]["id"], "call|1");
    assert_eq!(calls[1]["id"], "toolu_fresh");
    assert!(!body.to_string().contains(&sent_id));
}

#[test]
fn b1_unknown_block_and_envelope_are_never_silent() {
    let blocks = json!([
        {"type": "text", "text": "a"},
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
        {"type": "future_block", "x": 1}
    ]);
    let src = anthropic_response(blocks, "end_turn", simple_usage());
    let err = with_cx(Reject, &none(), |cx| {
        b1::response(src.clone(), cx, JsonAnswer::default())
    })
    .unwrap_err();
    assert_eq!(err, unsupported("server_tool_use"));
    let (out, report) = with_cx(Drop, &none(), |cx| {
        b1::response(src, cx, JsonAnswer::default())
    })
    .unwrap();
    assert!(report.dropped().any(|f| f == "server_tool_use"));
    assert!(report.dropped().any(|f| f == "future_block"));
    assert_eq!(to_json(&out)["choices"][0]["message"]["content"], "a");

    let mut extra = anthropic_response(json!([]), "end_turn", simple_usage());
    extra
        .extra
        .insert("container".to_owned(), json!({"id": "c"}));
    let (_, report) = with_cx(Reject, &none(), |cx| {
        b1::response(extra, cx, JsonAnswer::default())
    })
    .unwrap();
    assert!(has(&report, "response.container", Fidelity::Lossy));
}

#[test]
fn b1_citations_are_reported_lost() {
    let src = anthropic_response(
        json!([{"type": "text", "text": "a", "citations": [{"type": "char_location", "cited_text": "q"}]}]),
        "end_turn",
        simple_usage(),
    );
    let (out, report) = with_cx(Reject, &none(), |cx| {
        b1::response(src, cx, JsonAnswer::default())
    })
    .unwrap();
    assert_eq!(to_json(&out)["choices"][0]["message"]["content"], "a");
    assert!(has(&report, "citations", Fidelity::Lossy));
}

// doc example, not recorded (Anthropic streaming events).
fn anthropic_stream_text_and_tool() -> Vec<Value> {
    vec![
        json!({"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
               "model": "claude-sonnet-4-5", "content": [], "stop_reason": null, "stop_sequence": null,
               "usage": {"input_tokens": 25, "cache_read_input_tokens": 10, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "ping"}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use",
               "id": "toolu_1", "name": "get_weather", "input": {}}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"ci"}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "ty\":\"SF\"}"}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null},
               "usage": {"output_tokens": 40}}),
        json!({"type": "message_stop"}),
    ]
}

async fn b1_stream(
    values: Vec<Value>,
    policy: UnsupportedPolicy,
    answer: JsonAnswer,
) -> Outcome<chat::Chunk> {
    let out = with_cx(policy, &none(), |cx| {
        b1::stream(feed::<messages::StreamEvent>(values), cx, answer)
    });
    collect(out).await
}

#[tokio::test]
async fn b1_stream_orders_role_content_tool_finish_usage() {
    let out = b1_stream(
        anthropic_stream_text_and_tool(),
        Reject,
        JsonAnswer::default(),
    )
    .await;
    assert_eq!(out.fault, None);
    let chunks = out.json();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunk_texts(&chunks, "/choices/0/delta/content"), "Hello");
    let calls: Vec<Value> = delta_values(&chunks, "tool_calls")
        .into_iter()
        .flat_map(|c| c.as_array().cloned().unwrap_or_default())
        .collect();
    assert_eq!(calls[0]["id"], "toolu_1");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    let args: String = calls
        .iter()
        .filter_map(|c| c["function"]["arguments"].as_str())
        .collect();
    assert_eq!(args, "{\"city\":\"SF\"}");
    let finish = chunks
        .iter()
        .position(|c| c["choices"][0]["finish_reason"].is_string())
        .unwrap();
    assert_eq!(chunks[finish]["choices"][0]["finish_reason"], "tool_calls");
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["prompt_tokens"], 35);
    assert_eq!(last["usage"]["completion_tokens"], 40);
    assert_eq!(last["usage"]["prompt_tokens_details"]["cached_tokens"], 10);
    assert!(out.report().lossless());
}

#[tokio::test]
async fn b1_stream_thinking_signature_and_redacted_survive() {
    let values = vec![
        json!({"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "c", "content": [], "usage": {"input_tokens": 1, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "redacted_thinking", "data": "OPAQUE"}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}}),
        json!({"type": "message_stop"}),
    ];
    let out = b1_stream(values, Reject, JsonAnswer::default()).await;
    let chunks = out.json();
    assert_eq!(
        chunk_texts(&chunks, "/choices/0/delta/reasoning_content"),
        "hmm"
    );
    let blocks: Vec<Value> = delta_values(&chunks, "thinking_blocks")
        .into_iter()
        .flat_map(|b| b.as_array().cloned().unwrap_or_default())
        .collect();
    assert!(
        blocks
            .iter()
            .any(|b| b["signature"] == "SIG" && b["thinking"] == "hmm")
    );
    assert!(
        blocks
            .iter()
            .any(|b| b["type"] == "redacted_thinking" && b["data"] == "OPAQUE")
    );
}

#[tokio::test]
async fn b1_stream_error_truncation_and_empty_end_with_a_fixed_fault() {
    let error_event =
        json!({"type": "error", "error": {"type": "overloaded_error", "message": SECRET}});
    let mut after_error = anthropic_stream_text_and_tool();
    after_error.truncate(4);
    after_error.push(error_event);
    let mut cut = anthropic_stream_text_and_tool();
    cut.truncate(5);
    let mut no_stop = anthropic_stream_text_and_tool();
    no_stop.pop();
    for (name, values, fault) in [
        ("error event", after_error, StreamFault::Overloaded),
        ("truncated", cut, StreamFault::Truncated),
        ("empty", Vec::new(), StreamFault::Truncated),
        ("cut after message_delta", no_stop, StreamFault::Truncated),
    ] {
        let out = b1_stream(values, Reject, JsonAnswer::default()).await;
        assert_eq!(out.fault, Some(fault), "{name}");
        assert!(
            out.report.is_some(),
            "{name}: the report precedes the fault"
        );
        assert_clean(fault, &out.json(), name);
    }
}

#[tokio::test]
async fn b1_stream_unknown_event_follows_the_policy() {
    let mut values = anthropic_stream_text_and_tool();
    values.insert(3, json!({"type": "future_event", "x": 1}));
    let out = b1_stream(values.clone(), Reject, JsonAnswer::default()).await;
    assert_eq!(out.fault, Some(StreamFault::Unsupported));
    let out = b1_stream(values, Drop, JsonAnswer::default()).await;
    assert_eq!(out.fault, None);
    assert!(out.report().dropped().any(|f| f == "future_event"));
    assert_eq!(
        chunk_texts(&out.json(), "/choices/0/delta/content"),
        "Hello"
    );
}

#[tokio::test]
async fn b1_stream_forced_json_tool_streams_as_content() {
    let answer = forced_json_answer(&schema_request());
    let values = vec![
        json!({"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "c", "content": [], "usage": {"input_tokens": 1, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": b1::RESPONSE_FORMAT_TOOL, "input": {}}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"t\":"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "21}"}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 2}}),
        json!({"type": "message_stop"}),
    ];
    let out = b1_stream(values, Reject, answer).await;
    let chunks = out.json();
    assert_eq!(
        chunk_texts(&chunks, "/choices/0/delta/content"),
        "{\"t\":21}"
    );
    assert!(delta_values(&chunks, "tool_calls").is_empty());
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["finish_reason"] == "stop")
    );
    assert!(has(out.report(), "response_format", Fidelity::Lossy));
}

// doc example, not recorded (OpenAI Responses response object).
fn responses_body(output: Value, status: &str, usage: Value) -> responses::Response {
    parse(json!({
        "id": "resp_67ccd2bed1ec8190b14f964abc0542670bb6a6b452d3795b",
        "object": "response",
        "created_at": 1741476542,
        "status": status,
        "model": "gpt-5",
        "output": output,
        "usage": usage,
        "error": null,
        "incomplete_details": null,
        "instructions": null,
        "metadata": {},
        "parallel_tool_calls": true,
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "store": false,
        "service_tier": "default"
    }))
}

fn responses_usage_value() -> Value {
    json!({"input_tokens": 36, "input_tokens_details": {"cached_tokens": 12},
           "output_tokens": 87, "output_tokens_details": {"reasoning_tokens": 30}, "total_tokens": 123})
}

fn responses_output() -> Value {
    json!([
        {"type": "reasoning", "id": "rs_6820f", "summary": [{"type": "summary_text", "text": "Plan A."}],
         "encrypted_content": "gAAAAAB-opaque"},
        {"type": "message", "id": "msg_67ccd", "status": "completed", "role": "assistant",
         "content": [{"type": "output_text", "text": "Hi!", "annotations": []}]},
        {"type": "function_call", "id": "fc_67ccd", "call_id": "call_abc123", "name": "get_weather",
         "arguments": "{\"city\":\"SF\"}", "status": "completed"}
    ])
}

#[test]
fn b2_response_maps_items_and_hides_item_ids() {
    let src = responses_body(responses_output(), "completed", responses_usage_value());
    let (out, report) = with_cx(Reject, &none(), |cx| b2::response(src, cx)).unwrap();
    let body = to_json(&out);
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], "Hi!");
    assert_eq!(message["reasoning_content"], "Plan A.");
    assert_eq!(message["tool_calls"][0]["id"], "call_abc123");
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(body["usage"]["prompt_tokens"], 36);
    assert_eq!(body["usage"]["completion_tokens"], 87);
    assert_eq!(body["usage"]["total_tokens"], 123);
    assert_eq!(
        body["usage"]["completion_tokens_details"]["reasoning_tokens"],
        30
    );
    assert_eq!(
        message["reasoning_items"][0]["encrypted_content"],
        "gAAAAAB-opaque"
    );
    let text = body.to_string();
    assert!(
        !text.contains("fc_67ccd") && !text.contains("msg_67ccd"),
        "{text}"
    );
    assert!(report.lossless(), "{report:?}");
}

#[test]
fn b2_reasoning_items_replay_only_to_the_same_family() {
    let src = responses_body(responses_output(), "completed", responses_usage_value());
    let (out, _) = with_cx(Reject, &none(), |cx| b2::response(src, cx)).unwrap();
    let message = to_json(&out)["choices"][0]["message"].clone();
    let history: chat::Request = parse(json!({"model": "g", "messages": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "Hi!", "reasoning_items": message["reasoning_items"]},
        {"role": "user", "content": "again"}]}));
    let table = EffortTable::default();
    let mut same = cx(&table, ModelCaps::default(), Reject);
    same.same_provider_family = true;
    let (sent, report) = b2::request(&history, &same).unwrap();
    let input = to_json(&sent)["input"].clone();
    assert_eq!(input[1]["type"], "reasoning");
    assert_eq!(input[1]["encrypted_content"], "gAAAAAB-opaque");
    assert!(has(&report, "reasoning_items", Fidelity::Mapped));
    let other = cx(&table, ModelCaps::default(), Reject);
    let (sent, report) = b2::request(&history, &other).unwrap();
    assert!(!to_json(&sent).to_string().contains("gAAAAAB-opaque"));
    assert!(has(&report, "reasoning_items", Fidelity::Lossy));
}

#[test]
fn b2_incomplete_refusal_and_builtin_items() {
    let refusal = json!([{"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "No."}]}]);
    let src = responses_body(refusal, "completed", responses_usage_value());
    let (out, _) = with_cx(Reject, &none(), |cx| b2::response(src, cx)).unwrap();
    assert_eq!(to_json(&out)["choices"][0]["message"]["refusal"], "No.");
    for (reason, finish) in [
        ("max_output_tokens", "length"),
        ("content_filter", "content_filter"),
    ] {
        let mut src = responses_body(json!([]), "incomplete", responses_usage_value());
        src.incomplete_details = litellm_protocol::Nullable::Value(json!({"reason": reason}));
        let (out, _) = with_cx(Reject, &none(), |cx| b2::response(src, cx)).unwrap();
        assert_eq!(to_json(&out)["choices"][0]["finish_reason"], finish);
    }
    let search = json!([{"type": "web_search_call", "id": "ws_1", "status": "completed"},
                        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "t", "annotations": [{"type": "url_citation"}]}]}]);
    let src = responses_body(search, "completed", responses_usage_value());
    let err = with_cx(Reject, &none(), |cx| b2::response(src.clone(), cx)).unwrap_err();
    assert_eq!(err, unsupported("web_search_call"));
    let (out, report) = with_cx(Drop, &none(), |cx| b2::response(src, cx)).unwrap();
    assert_eq!(to_json(&out)["choices"][0]["message"]["content"], "t");
    assert!(report.dropped().any(|f| f == "web_search_call"));
    assert!(has(&report, "annotations", Fidelity::Lossy));
}

#[test]
fn b2_failed_or_unfinished_status_is_refused() {
    let failed = responses_body(json!([]), "failed", responses_usage_value());
    let err = with_cx(Drop, &none(), |cx| b2::response(failed, cx)).unwrap_err();
    assert_eq!(err, ResponseError::Upstream(StreamFault::Upstream));
    for status in ["cancelled", "in_progress", "queued"] {
        let src = responses_body(json!([]), status, responses_usage_value());
        let err = with_cx(Drop, &none(), |cx| b2::response(src, cx)).unwrap_err();
        assert_eq!(
            err,
            ResponseError::Bridge(BridgeError::Malformed {
                field: "status".to_owned()
            }),
            "{status}"
        );
    }
}

#[test]
fn b2_unknown_envelope_field_is_reported_not_dropped() {
    let mut src = responses_body(json!([]), "completed", responses_usage_value());
    src.extra.insert("content_filters".to_owned(), json!([]));
    let (_, report) = with_cx(Reject, &none(), |cx| b2::response(src, cx)).unwrap();
    assert!(has(&report, "response.content_filters", Fidelity::Lossy));
}

fn responses_stream() -> Vec<Value> {
    let resp =
        |status: &str| json!({"id": "resp_1", "model": "gpt-5", "status": status, "output": []});
    vec![
        json!({"type": "response.created", "response": resp("in_progress"), "sequence_number": 0}),
        json!({"type": "response.in_progress", "response": resp("in_progress")}),
        json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "rs_1", "summary": []}}),
        json!({"type": "response.reasoning_summary_part.added", "item_id": "rs_1", "output_index": 0, "summary_index": 0}),
        json!({"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "output_index": 0, "summary_index": 0, "delta": "Plan"}),
        json!({"type": "response.reasoning_summary_text.done", "item_id": "rs_1", "output_index": 0, "summary_index": 0, "text": "Plan"}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Plan"}], "encrypted_content": "ENC"}}),
        json!({"type": "response.output_item.added", "output_index": 1, "item": {"type": "message", "id": "msg_1", "role": "assistant", "content": []}}),
        json!({"type": "response.content_part.added", "item_id": "msg_1", "output_index": 1, "content_index": 0, "part": {"type": "output_text", "text": ""}}),
        json!({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 1, "content_index": 0, "delta": "Hel"}),
        json!({"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 1, "content_index": 0, "delta": "lo"}),
        json!({"type": "response.output_text.done", "item_id": "msg_1", "output_index": 1, "content_index": 0, "text": "Hello"}),
        json!({"type": "response.output_item.done", "output_index": 1, "item": {"type": "message", "id": "msg_1"}}),
        json!({"type": "response.output_item.added", "output_index": 2, "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f", "arguments": ""}}),
        json!({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 2, "delta": "{\"a\":1}"}),
        json!({"type": "response.function_call_arguments.done", "item_id": "fc_1", "output_index": 2, "arguments": "{\"a\":1}"}),
        json!({"type": "response.output_item.done", "output_index": 2, "item": {"type": "function_call", "id": "fc_1"}}),
        json!({"type": "response.completed", "response": {"id": "resp_1", "model": "gpt-5", "status": "completed", "usage": responses_usage_value()}}),
    ]
}

async fn b2_stream(values: Vec<Value>, policy: UnsupportedPolicy) -> Outcome<chat::Chunk> {
    let out = with_cx(policy, &none(), |cx| {
        b2::stream(feed::<responses::StreamEvent>(values), cx)
    });
    collect(out).await
}

#[tokio::test]
async fn b2_stream_maps_items_to_chunks() {
    let out = b2_stream(responses_stream(), Reject).await;
    assert_eq!(out.fault, None);
    let chunks = out.json();
    assert_eq!(chunk_texts(&chunks, "/choices/0/delta/content"), "Hello");
    assert_eq!(
        chunk_texts(&chunks, "/choices/0/delta/reasoning_content"),
        "Plan"
    );
    let all = Value::Array(chunks.clone()).to_string();
    assert!(
        all.contains("\"id\":\"call_1\"") && !all.contains("fc_1") && !all.contains("msg_1"),
        "{all}"
    );
    assert!(all.contains("reasoning_items") && all.contains("ENC"));
    let finish = chunks
        .iter()
        .find(|c| c["choices"][0]["finish_reason"].is_string())
        .unwrap();
    assert_eq!(finish["choices"][0]["finish_reason"], "tool_calls");
    let last = chunks.last().unwrap();
    assert_eq!(last["usage"]["prompt_tokens"], 36);
    assert_eq!(last["usage"]["completion_tokens"], 87);
    assert!(out.report().lossless(), "{:?}", out.report());
}

#[tokio::test]
async fn b2_stream_failed_error_truncated_and_unknown() {
    let failed = json!({"type": "response.failed", "response": {"id": "r", "error": {"code": "rate_limit_exceeded", "message": SECRET}}});
    let error = json!({"type": "error", "code": "server_error", "message": SECRET});
    let mut cut = responses_stream();
    cut.truncate(11);
    for (name, values, fault) in [
        ("failed", vec![failed], StreamFault::RateLimited),
        ("error", vec![error], StreamFault::Upstream),
        ("truncated", cut, StreamFault::Truncated),
        ("empty", Vec::new(), StreamFault::Truncated),
    ] {
        let out = b2_stream(values, Reject).await;
        assert_eq!(out.fault, Some(fault), "{name}");
        assert_clean(fault, &out.json(), name);
    }
    let mut values = responses_stream();
    values.insert(
        3,
        json!({"type": "response.web_search_call.searching", "output_index": 9}),
    );
    let out = b2_stream(values.clone(), Reject).await;
    assert_eq!(out.fault, Some(StreamFault::Unsupported));
    let out = b2_stream(values, Drop).await;
    assert_eq!(out.fault, None);
    assert!(
        out.report()
            .dropped()
            .any(|f| f == "response.web_search_call.searching")
    );
}

fn chat_body(message: Value, finish: &str, usage: Value) -> chat::Response {
    parse(json!({
        "id": "chatcmpl-B9MBs8CjcvOU2jLn4n570S5qMJKcT",
        "object": "chat.completion",
        "created": 1741569952,
        "model": "gpt-4.1-2025-04-14",
        "choices": [{"index": 0, "message": message, "logprobs": null, "finish_reason": finish}],
        "usage": usage
    }))
}

fn chat_usage_value() -> Value {
    json!({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
           "prompt_tokens_details": {"cached_tokens": 20, "audio_tokens": 0},
           "completion_tokens_details": {"reasoning_tokens": 10, "audio_tokens": 0,
                                         "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}})
}

fn chat_message() -> Value {
    json!({"role": "assistant", "content": "Hi!", "refusal": null,
           "reasoning_content": "Think.",
           "tool_calls": [{"id": "call_9", "type": "function",
                           "function": {"name": "f", "arguments": "{\"a\":1}"}}]})
}

#[test]
fn b3_response_maps_reasoning_text_tool_and_usage() {
    let src = chat_body(chat_message(), "tool_calls", chat_usage_value());
    let (out, report) = with_cx(Reject, &none(), |cx| b3::response(src, cx)).unwrap();
    let body = to_json(&out);
    assert_eq!(body["type"], "message");
    assert_eq!(body["content"][0]["type"], "thinking");
    assert_eq!(body["content"][0]["thinking"], "Think.");
    assert_eq!(
        body["content"][0]["signature"], "",
        "unsigned reasoning never gets a signature"
    );
    assert_eq!(body["content"][1], json!({"type": "text", "text": "Hi!"}));
    assert_eq!(body["content"][2]["id"], "call_9");
    assert_eq!(body["content"][2]["input"], json!({"a": 1}));
    assert_eq!(body["stop_reason"], "tool_use");
    assert_eq!(body["usage"]["input_tokens"], 80);
    assert_eq!(body["usage"]["cache_read_input_tokens"], 20);
    assert_eq!(body["usage"]["output_tokens"], 50);
    assert!(has(&report, "usage.reasoning_tokens", Fidelity::Lossy));
    assert!(
        !has(&report, "usage.prediction_tokens", Fidelity::Lossy),
        "zero counts are not a loss"
    );
}

#[test]
fn b3_finish_reason_rows_signed_blocks_and_extra_content() {
    for (finish, stop, lossy) in [
        ("stop", "end_turn", false),
        ("length", "max_tokens", false),
        ("tool_calls", "tool_use", false),
        ("content_filter", "refusal", false),
        ("function_call", "tool_use", false),
        ("weird", "end_turn", true),
    ] {
        let src = chat_body(
            json!({"role": "assistant", "content": "x"}),
            finish,
            json!({"prompt_tokens": 1, "completion_tokens": 1}),
        );
        let (out, report) = with_cx(Reject, &none(), |cx| b3::response(src, cx)).unwrap();
        assert_eq!(to_json(&out)["stop_reason"], stop, "{finish}");
        assert_eq!(
            has(&report, "finish_reason", Fidelity::Lossy),
            lossy,
            "{finish}"
        );
    }
    let signed = json!({"role": "assistant", "content": "x", "reasoning_content": "deep",
        "thinking_blocks": [{"type": "thinking", "thinking": "deep", "signature": "SIG"},
                            {"type": "redacted_thinking", "data": "RED"}]});
    let src = chat_body(
        signed,
        "stop",
        json!({"prompt_tokens": 1, "completion_tokens": 1}),
    );
    let (out, _) = with_cx(Reject, &none(), |cx| b3::response(src, cx)).unwrap();
    let content = &to_json(&out)["content"];
    assert_eq!(content[0]["thinking"], "deep");
    assert_eq!(content[0]["signature"], "SIG");
    assert_eq!(
        content[1],
        json!({"type": "redacted_thinking", "data": "RED"})
    );
    assert_eq!(content[2]["text"], "x");

    let audio = json!({"role": "assistant", "content": "x", "audio": {"id": "a"}});
    let src = chat_body(
        audio,
        "stop",
        json!({"prompt_tokens": 1, "completion_tokens": 1}),
    );
    let (_, report) = with_cx(Reject, &none(), |cx| b3::response(src, cx)).unwrap();
    assert!(has(&report, "message.audio", Fidelity::Lossy));
}

#[test]
fn b3_refusal_logprobs_and_extra_choices_are_reported() {
    let mut src = chat_body(
        json!({"role": "assistant", "content": null, "refusal": "No."}),
        "stop",
        json!({"prompt_tokens": 1, "completion_tokens": 1}),
    );
    src.choices[0].logprobs = litellm_protocol::Nullable::Value(json!({"content": []}));
    let (out, report) = with_cx(Reject, &none(), |cx| b3::response(src.clone(), cx)).unwrap();
    let body = to_json(&out);
    assert_eq!(body["content"][0]["text"], "No.");
    assert_eq!(body["stop_reason"], "refusal");
    assert!(has(&report, "logprobs", Fidelity::Lossy));
    let mut second = src.choices[0].clone();
    second.index = 1;
    src.choices.push(second);
    let err = with_cx(Reject, &none(), |cx| b3::response(src.clone(), cx)).unwrap_err();
    assert_eq!(err, unsupported("choices"));
    let (_, report) = with_cx(Drop, &none(), |cx| b3::response(src, cx)).unwrap();
    assert!(report.dropped().any(|f| f == "choices"));
}

fn chat_chunks_text_and_tool() -> Vec<Value> {
    let chunk = |delta: Value, finish: Value| {
        json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    };
    vec![
        chunk(json!({"role": "assistant", "content": ""}), Value::Null),
        chunk(json!({"reasoning_content": "Th"}), Value::Null),
        chunk(json!({"content": "Hel"}), Value::Null),
        chunk(json!({"content": "lo"}), Value::Null),
        chunk(
            json!({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "f", "arguments": ""}}]}),
            Value::Null,
        ),
        chunk(
            json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"a\":"}}]}),
            Value::Null,
        ),
        chunk(
            json!({"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}),
            Value::Null,
        ),
        chunk(json!({}), json!("tool_calls")),
        json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [],
               "usage": chat_usage_value()}),
    ]
}

async fn b3_stream(
    values: Vec<Value>,
    policy: UnsupportedPolicy,
) -> Outcome<messages::StreamEvent> {
    let out = with_cx(policy, &none(), |cx| {
        b3::stream(feed::<chat::Chunk>(values), cx)
    });
    collect(out).await
}

#[tokio::test]
async fn b3_stream_orders_blocks_and_carries_usage_on_message_delta() {
    let out = b3_stream(chat_chunks_text_and_tool(), Reject).await;
    assert_eq!(out.fault, None);
    let events = out.json();
    let kinds = kinds(&events);
    assert_eq!(kinds.first().map(String::as_str), Some("message_start"));
    assert_eq!(kinds[kinds.len() - 2], "message_delta");
    assert_eq!(kinds.last().map(String::as_str), Some("message_stop"));
    let starts: Vec<&Value> = events
        .iter()
        .filter(|e| e["type"] == "content_block_start")
        .collect();
    assert_eq!(
        starts
            .iter()
            .map(|e| e["content_block"]["type"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["thinking", "text", "tool_use"]
    );
    assert_eq!(starts[2]["content_block"]["id"], "call_1");
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "content_block_stop")
            .count(),
        starts.len(),
        "every opened block is closed"
    );
    assert_eq!(chunk_texts(&events, "/delta/text"), "Hello");
    assert_eq!(chunk_texts(&events, "/delta/partial_json"), "{\"a\":1}");
    let delta = &events[events.len() - 2];
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
    assert_eq!(delta["usage"]["input_tokens"], 80);
    assert_eq!(delta["usage"]["cache_read_input_tokens"], 20);
    assert_eq!(delta["usage"]["output_tokens"], 50);
    assert!(has(out.report(), "usage.reasoning_tokens", Fidelity::Lossy));
}

#[tokio::test]
async fn b3_stream_thinking_blocks_signature_error_truncation_and_empty() {
    let chunk = |delta: Value, finish: Value| json!({"id": "c", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    let out = b3_stream(
        vec![
            chunk(
                json!({"thinking_blocks": [{"type": "thinking", "thinking": "deep"}]}),
                Value::Null,
            ),
            chunk(
                json!({"thinking_blocks": [{"type": "thinking", "signature": "SIG"}]}),
                Value::Null,
            ),
            chunk(
                json!({"thinking_blocks": [{"type": "redacted_thinking", "data": "RED"}]}),
                Value::Null,
            ),
            chunk(json!({"content": "x"}), json!("stop")),
        ],
        Reject,
    )
    .await;
    let events = out.json();
    assert!(
        events
            .iter()
            .any(|e| e["delta"]["type"] == "signature_delta" && e["delta"]["signature"] == "SIG")
    );
    assert!(
        events
            .iter()
            .any(|e| e["content_block"]["type"] == "redacted_thinking"
                && e["content_block"]["data"] == "RED")
    );
    let error = json!({"id": "c", "choices": [], "error": {"message": SECRET, "type": "server_error", "code": "x"}});
    for (name, values) in [
        (
            "error chunk",
            vec![chunk(json!({"content": "a"}), Value::Null), error],
        ),
        (
            "truncated",
            vec![chunk(json!({"content": "a"}), Value::Null)],
        ),
        ("empty", Vec::new()),
    ] {
        let out = b3_stream(values, Reject).await;
        let fault = out.fault.unwrap_or_else(|| panic!("{name}: no fault"));
        assert_clean(fault, &out.json(), name);
        assert!(
            out.json().iter().all(|e| e["type"] != "message_stop"),
            "{name}"
        );
    }
}

#[tokio::test]
async fn b3_stream_second_choice_follows_the_policy() {
    let chunk = |index: u32, delta: Value, finish: Value| json!({"id": "c", "model": "m", "choices": [{"index": index, "delta": delta, "finish_reason": finish}]});
    let values = vec![
        chunk(0, json!({"content": "x"}), Value::Null),
        chunk(1, json!({"content": "y"}), Value::Null),
        chunk(0, json!({}), json!("stop")),
        chunk(1, json!({}), json!("stop")),
    ];
    let out = b3_stream(values.clone(), Reject).await;
    assert_eq!(out.fault, Some(StreamFault::Unsupported));
    let out = b3_stream(values, Drop).await;
    assert_eq!(out.fault, None);
    assert!(out.report().dropped().any(|f| f == "choices"));
    assert_eq!(chunk_texts(&out.json(), "/delta/text"), "x");
}

#[test]
fn b4_response_maps_reasoning_without_leaking_encrypted_content() {
    let src = responses_body(responses_output(), "completed", responses_usage_value());
    let (out, report) = with_cx(Reject, &none(), |cx| b4::response(src, cx)).unwrap();
    let body = to_json(&out);
    assert_eq!(body["content"][0]["type"], "thinking");
    assert_eq!(body["content"][0]["thinking"], "Plan A.");
    assert_eq!(body["content"][0]["signature"], "");
    assert_eq!(body["content"][1]["text"], "Hi!");
    assert_eq!(body["content"][2]["id"], "call_abc123");
    assert_eq!(body["content"][2]["input"], json!({"city": "SF"}));
    assert_eq!(body["stop_reason"], "tool_use");
    assert_eq!(body["usage"]["input_tokens"], 24);
    assert_eq!(body["usage"]["cache_read_input_tokens"], 12);
    assert_eq!(body["usage"]["output_tokens"], 87);
    let text = body.to_string();
    assert!(
        !text.contains("gAAAAAB-opaque") && !text.contains("fc_67ccd"),
        "{text}"
    );
    assert!(has(&report, "reasoning.encrypted_content", Fidelity::Lossy));
    assert!(has(&report, "usage.reasoning_tokens", Fidelity::Lossy));
}

#[test]
fn b4_stop_reasons_and_unsupported_items() {
    for (reason, expected) in [
        ("max_output_tokens", "max_tokens"),
        ("content_filter", "refusal"),
    ] {
        let mut src = responses_body(
            json!([{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "t"}]}]),
            "incomplete",
            responses_usage_value(),
        );
        src.incomplete_details = litellm_protocol::Nullable::Value(json!({"reason": reason}));
        let (out, _) = with_cx(Reject, &none(), |cx| b4::response(src, cx)).unwrap();
        assert_eq!(to_json(&out)["stop_reason"], expected);
    }
    let refusal = json!([{"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "No."}]}]);
    let (out, _) = with_cx(Reject, &none(), |cx| {
        b4::response(
            responses_body(refusal, "completed", responses_usage_value()),
            cx,
        )
    })
    .unwrap();
    assert_eq!(to_json(&out)["stop_reason"], "refusal");
    let search = json!([{"type": "web_search_call", "id": "ws_1", "status": "completed"},
                        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "t"}]}]);
    let src = responses_body(search, "completed", responses_usage_value());
    let err = with_cx(Reject, &none(), |cx| b4::response(src.clone(), cx)).unwrap_err();
    assert_eq!(err, unsupported("web_search_call"));
    let (out, report) = with_cx(Drop, &none(), |cx| b4::response(src, cx)).unwrap();
    assert_eq!(to_json(&out)["content"][0]["text"], "t");
    assert!(report.dropped().any(|f| f == "web_search_call"));
}

async fn b4_stream(
    values: Vec<Value>,
    policy: UnsupportedPolicy,
) -> Outcome<messages::StreamEvent> {
    let out = with_cx(policy, &none(), |cx| {
        b4::stream(feed::<responses::StreamEvent>(values), cx)
    });
    collect(out).await
}

#[tokio::test]
async fn b4_stream_maps_events_in_order_and_hides_encrypted_content() {
    let out = b4_stream(responses_stream(), Reject).await;
    assert_eq!(out.fault, None);
    let events = out.json();
    let kinds = kinds(&events);
    assert_eq!(kinds.first().map(String::as_str), Some("message_start"));
    assert_eq!(kinds[kinds.len() - 2], "message_delta");
    assert_eq!(kinds.last().map(String::as_str), Some("message_stop"));
    let starts: Vec<&str> = events
        .iter()
        .filter(|e| e["type"] == "content_block_start")
        .map(|e| e["content_block"]["type"].as_str().unwrap())
        .collect();
    assert_eq!(starts, ["thinking", "text", "tool_use"]);
    assert_eq!(chunk_texts(&events, "/delta/thinking"), "Plan");
    assert_eq!(chunk_texts(&events, "/delta/text"), "Hello");
    let delta = &events[events.len() - 2];
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
    assert_eq!(delta["usage"]["input_tokens"], 24);
    assert_eq!(delta["usage"]["output_tokens"], 87);
    assert!(!Value::Array(events).to_string().contains("ENC"));
    assert!(has(
        out.report(),
        "reasoning.encrypted_content",
        Fidelity::Lossy
    ));
}

#[tokio::test]
async fn b4_stream_failed_truncated_and_empty_end_with_a_fixed_fault() {
    let failed = json!({"type": "response.failed", "response": {"id": "r", "error": {"code": "server_is_overloaded", "message": SECRET}}});
    let mut cut = responses_stream();
    cut.truncate(10);
    for (name, values, fault) in [
        ("failed", vec![failed], StreamFault::Overloaded),
        ("truncated", cut, StreamFault::Truncated),
        ("empty", Vec::new(), StreamFault::Truncated),
    ] {
        let out = b4_stream(values, Reject).await;
        assert_eq!(out.fault, Some(fault), "{name}");
        assert_clean(fault, &out.json(), name);
    }
}

#[test]
fn b5_response_builds_items_and_keeps_call_ids() {
    let src = chat_body(chat_message(), "tool_calls", chat_usage_value());
    let (out, report) = with_cx(Reject, &none(), |cx| b5::response(src, cx)).unwrap();
    let body = to_json(&out);
    assert_eq!(body["object"], "response");
    assert_eq!(body["status"], "completed");
    let output = body["output"].as_array().unwrap();
    assert_eq!(
        output
            .iter()
            .map(|i| i["type"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["reasoning", "message", "function_call"]
    );
    assert_eq!(output[0]["summary"][0]["text"], "Think.");
    assert_eq!(output[1]["content"][0]["text"], "Hi!");
    assert_eq!(output[2]["call_id"], "call_9");
    let ids: Vec<&str> = output.iter().map(|i| i["id"].as_str().unwrap()).collect();
    assert!(ids[0].starts_with("rs_") && ids[1].starts_with("msg_") && ids[2].starts_with("fc_"));
    assert_eq!(body["usage"]["input_tokens"], 100);
    assert_eq!(body["usage"]["input_tokens_details"]["cached_tokens"], 20);
    assert_eq!(
        body["usage"]["output_tokens_details"]["reasoning_tokens"],
        10
    );
    assert_eq!(body["usage"]["total_tokens"], 150);
    assert!(report.lossless(), "{report:?}");
}

#[test]
fn b5_finish_reasons_and_signatures() {
    for (finish, status, reason) in [
        ("length", "incomplete", Some("max_output_tokens")),
        ("content_filter", "incomplete", Some("content_filter")),
        ("stop", "completed", None),
    ] {
        let src = chat_body(
            json!({"role": "assistant", "content": "x"}),
            finish,
            json!({"prompt_tokens": 1, "completion_tokens": 1}),
        );
        let (out, _) = with_cx(Reject, &none(), |cx| b5::response(src, cx)).unwrap();
        let body = to_json(&out);
        assert_eq!(body["status"], status);
        assert_eq!(body["incomplete_details"]["reason"].as_str(), reason);
    }
    let signed = json!({"role": "assistant", "content": "x", "thinking_blocks": [
        {"type": "thinking", "thinking": "deep", "signature": "SIG"}, {"type": "redacted_thinking", "data": "RED"}]});
    let src = chat_body(
        signed,
        "stop",
        json!({"prompt_tokens": 1, "completion_tokens": 1}),
    );
    let (out, report) = with_cx(Reject, &none(), |cx| b5::response(src, cx)).unwrap();
    let text = to_json(&out).to_string();
    assert!(!text.contains("SIG") && !text.contains("RED"), "{text}");
    assert!(text.contains("deep"));
    assert!(has(&report, "reasoning.signature", Fidelity::Lossy));
    assert!(has(&report, "reasoning.redacted", Fidelity::Lossy));
}

async fn b5_stream(
    values: Vec<Value>,
    policy: UnsupportedPolicy,
) -> Outcome<responses::StreamEvent> {
    let out = with_cx(policy, &none(), |cx| {
        b5::stream(feed::<chat::Chunk>(values), cx)
    });
    collect(out).await
}

#[tokio::test]
async fn b5_stream_emits_item_lifecycle_and_completed_response() {
    let out = b5_stream(chat_chunks_text_and_tool(), Reject).await;
    assert_eq!(out.fault, None);
    let events = out.json();
    let kinds = kinds(&events);
    assert_eq!(kinds[0], "response.created");
    assert_eq!(kinds.last().map(String::as_str), Some("response.completed"));
    assert_eq!(
        typed_texts(&events, "response.output_text.delta", "delta"),
        "Hello"
    );
    assert_eq!(
        typed_texts(&events, "response.function_call_arguments.delta", "delta"),
        "{\"a\":1}"
    );
    let seq: Vec<u64> = events
        .iter()
        .map(|e| e["sequence_number"].as_u64().unwrap())
        .collect();
    assert!(seq.windows(2).all(|w| w[0] < w[1]), "{seq:?}");
    let done = events.last().unwrap();
    assert_eq!(done["response"]["usage"]["input_tokens"], 100);
    assert_eq!(done["response"]["usage"]["output_tokens"], 50);
    let output = done["response"]["output"].as_array().unwrap();
    assert!(output.iter().any(|i| i["type"] == "function_call"
        && i["call_id"] == "call_1"
        && i["arguments"] == "{\"a\":1}"));
    assert!(output.iter().any(|i| i["type"] == "message"));
}

#[tokio::test]
async fn b5_stream_length_error_truncation_and_empty() {
    let chunk = |delta: Value, finish: Value| json!({"id": "c", "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    let out = b5_stream(
        vec![chunk(json!({"content": "a"}), json!("length"))],
        Reject,
    )
    .await;
    assert_eq!(out.fault, None);
    let last = out.json().pop().unwrap();
    assert_eq!(last["type"], "response.incomplete");
    assert_eq!(
        last["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    let error =
        json!({"id": "c", "choices": [], "error": {"message": SECRET, "type": "server_error"}});
    for (name, values) in [
        (
            "error chunk",
            vec![chunk(json!({"content": "a"}), Value::Null), error],
        ),
        (
            "truncated",
            vec![chunk(json!({"content": "a"}), Value::Null)],
        ),
        ("empty", Vec::new()),
    ] {
        let out = b5_stream(values, Reject).await;
        let fault = out.fault.unwrap_or_else(|| panic!("{name}: no fault"));
        assert_clean(fault, &out.json(), name);
        assert!(
            out.json().iter().all(|e| e["type"] != "response.completed"),
            "{name}"
        );
    }
}

/// `stream_reasoning_maps_across`: reasoning text and its opaque state map between the three
/// protocols in both directions of every bridge, and opaque state reaches only the protocol
/// that can replay it.
#[tokio::test]
async fn stream_reasoning_maps_across() {
    let values = vec![
        json!({"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "c", "content": [], "usage": {"input_tokens": 1, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "T"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}),
        json!({"type": "message_stop"}),
    ];
    let chunks = b1_stream(values, Reject, JsonAnswer::default())
        .await
        .json();
    assert_eq!(
        chunk_texts(&chunks, "/choices/0/delta/reasoning_content"),
        "T",
        "B1: thinking_delta -> reasoning_content"
    );
    assert!(
        Value::Array(chunks).to_string().contains("SIG"),
        "B1: signature kept for the continuity wrapper"
    );

    let chunks = b2_stream(responses_stream(), Reject).await.json();
    assert_eq!(
        chunk_texts(&chunks, "/choices/0/delta/reasoning_content"),
        "Plan",
        "B2: reasoning summary -> reasoning_content"
    );
    assert!(
        Value::Array(chunks).to_string().contains("ENC"),
        "B2: encrypted_content kept for replay"
    );

    let chat_reasoning = vec![
        json!({"id": "c", "model": "m", "choices": [{"index": 0, "delta": {"reasoning_content": "R"}, "finish_reason": "stop"}]}),
    ];
    let events = b3_stream(chat_reasoning.clone(), Reject).await.json();
    assert_eq!(
        chunk_texts(&events, "/delta/thinking"),
        "R",
        "B3: reasoning_content -> thinking_delta"
    );

    let events = b4_stream(responses_stream(), Reject).await.json();
    assert_eq!(
        chunk_texts(&events, "/delta/thinking"),
        "Plan",
        "B4: reasoning summary -> thinking_delta"
    );
    assert!(
        !Value::Array(events).to_string().contains("ENC"),
        "B4: encrypted_content never shown as a signature"
    );

    let events = b5_stream(chat_reasoning, Reject).await.json();
    assert!(
        Value::Array(events).to_string().contains("\"R\""),
        "B5: reasoning_content -> reasoning item"
    );
}

/// Every pair of usage protocols: the prompt-side and output-side totals survive, so a
/// conversion never under-counts, and subsets (cache, reasoning, audio) stay inside them.
struct UsageCase {
    name: &'static str,
    input: u64,
    cache_read: u64,
    cache_write: u64,
    audio_in: u64,
    output: u64,
    reasoning: u64,
    audio_out: u64,
}

const USAGE_CASES: [UsageCase; 5] = [
    UsageCase {
        name: "plain",
        input: 120,
        cache_read: 0,
        cache_write: 0,
        audio_in: 0,
        output: 30,
        reasoning: 0,
        audio_out: 0,
    },
    UsageCase {
        name: "cache read",
        input: 120,
        cache_read: 100,
        cache_write: 0,
        audio_in: 0,
        output: 30,
        reasoning: 0,
        audio_out: 0,
    },
    UsageCase {
        name: "cache write",
        input: 120,
        cache_read: 10,
        cache_write: 40,
        audio_in: 0,
        output: 30,
        reasoning: 0,
        audio_out: 0,
    },
    UsageCase {
        name: "reasoning",
        input: 7,
        cache_read: 0,
        cache_write: 0,
        audio_in: 0,
        output: 900,
        reasoning: 800,
        audio_out: 0,
    },
    UsageCase {
        name: "audio",
        input: 50,
        cache_read: 5,
        cache_write: 0,
        audio_in: 20,
        output: 60,
        reasoning: 10,
        audio_out: 15,
    },
];

impl UsageCase {
    fn messages(&self) -> Value {
        json!({"input_tokens": self.input - self.cache_read - self.cache_write,
               "cache_read_input_tokens": self.cache_read,
               "cache_creation_input_tokens": self.cache_write,
               "output_tokens": self.output})
    }

    fn chat(&self) -> Value {
        json!({"prompt_tokens": self.input, "completion_tokens": self.output,
               "total_tokens": self.input + self.output,
               "prompt_tokens_details": {"cached_tokens": self.cache_read + self.cache_write, "audio_tokens": self.audio_in},
               "completion_tokens_details": {"reasoning_tokens": self.reasoning, "audio_tokens": self.audio_out}})
    }

    fn responses(&self) -> Value {
        json!({"input_tokens": self.input, "output_tokens": self.output,
               "total_tokens": self.input + self.output,
               "input_tokens_details": {"cached_tokens": self.cache_read + self.cache_write},
               "output_tokens_details": {"reasoning_tokens": self.reasoning}})
    }
}

fn n(value: &Value, key: &str) -> u64 {
    value[key].as_u64().unwrap_or(0)
}

fn messages_totals(usage: &Value) -> (u64, u64) {
    (
        n(usage, "input_tokens")
            + n(usage, "cache_read_input_tokens")
            + n(usage, "cache_creation_input_tokens"),
        n(usage, "output_tokens"),
    )
}

fn flat_totals(usage: &Value, input: &str, output: &str) -> (u64, u64) {
    (n(usage, input), n(usage, output))
}

#[test]
fn usage_totals_survive_every_bridge() {
    for case in USAGE_CASES {
        let want = (case.input, case.output);
        let text_chat = json!({"role": "assistant", "content": "x"});
        let message_output = json!([{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "x"}]}]);

        let src = anthropic_response(
            json!([{"type": "text", "text": "x"}]),
            "end_turn",
            case.messages(),
        );
        let (out, _) = with_cx(Reject, &none(), |cx| {
            b1::response(src, cx, JsonAnswer::default())
        })
        .unwrap();
        let usage = to_json(&out)["usage"].clone();
        assert_eq!(
            flat_totals(&usage, "prompt_tokens", "completion_tokens"),
            want,
            "b1 {}",
            case.name
        );
        assert_eq!(
            n(&usage, "total_tokens"),
            want.0 + want.1,
            "b1 {}",
            case.name
        );
        assert_eq!(
            n(&usage["prompt_tokens_details"], "cached_tokens"),
            case.cache_read,
            "b1 {}",
            case.name
        );

        let src = responses_body(message_output.clone(), "completed", case.responses());
        let (out, _) = with_cx(Reject, &none(), |cx| b2::response(src, cx)).unwrap();
        let usage = to_json(&out)["usage"].clone();
        assert_eq!(
            flat_totals(&usage, "prompt_tokens", "completion_tokens"),
            want,
            "b2 {}",
            case.name
        );
        assert_eq!(
            n(&usage["completion_tokens_details"], "reasoning_tokens"),
            case.reasoning,
            "b2 {}",
            case.name
        );

        let src = chat_body(text_chat.clone(), "stop", case.chat());
        let (out, _) = with_cx(Reject, &none(), |cx| b3::response(src, cx)).unwrap();
        assert_eq!(
            messages_totals(&to_json(&out)["usage"]),
            want,
            "b3 {}",
            case.name
        );

        let src = responses_body(message_output, "completed", case.responses());
        let (out, _) = with_cx(Reject, &none(), |cx| b4::response(src, cx)).unwrap();
        assert_eq!(
            messages_totals(&to_json(&out)["usage"]),
            want,
            "b4 {}",
            case.name
        );

        let src = chat_body(text_chat, "stop", case.chat());
        let (out, _) = with_cx(Reject, &none(), |cx| b5::response(src, cx)).unwrap();
        let usage = to_json(&out)["usage"].clone();
        assert_eq!(
            flat_totals(&usage, "input_tokens", "output_tokens"),
            want,
            "b5 {}",
            case.name
        );
        assert_eq!(
            n(&usage, "total_tokens"),
            want.0 + want.1,
            "b5 {}",
            case.name
        );
    }
}

#[tokio::test]
async fn usage_totals_survive_every_stream() {
    for case in USAGE_CASES {
        let want = (case.input, case.output);
        let mut usage = case.messages();
        let output = usage["output_tokens"].take();
        let values = vec![
            json!({"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "c", "content": [], "usage": usage}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": output}}),
            json!({"type": "message_stop"}),
        ];
        let chunks = b1_stream(values, Reject, JsonAnswer::default())
            .await
            .json();
        let last = chunks.last().unwrap()["usage"].clone();
        assert_eq!(
            flat_totals(&last, "prompt_tokens", "completion_tokens"),
            want,
            "b1 stream {}",
            case.name
        );

        let values = vec![
            json!({"id": "c", "model": "m", "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]}),
            json!({"id": "c", "model": "m", "choices": [], "usage": case.chat()}),
        ];
        let events = b3_stream(values.clone(), Reject).await.json();
        let delta = events
            .iter()
            .find(|e| e["type"] == "message_delta")
            .unwrap();
        assert_eq!(
            messages_totals(&delta["usage"]),
            want,
            "b3 stream {}",
            case.name
        );
        let events = b5_stream(values, Reject).await.json();
        let done = events.last().unwrap();
        assert_eq!(
            flat_totals(&done["response"]["usage"], "input_tokens", "output_tokens"),
            want,
            "b5 stream {}",
            case.name
        );
    }
}

#[test]
fn usage_lossy_rows_name_the_lost_breakdown() {
    let audio = &USAGE_CASES[4];
    let src = chat_body(
        json!({"role": "assistant", "content": "x"}),
        "stop",
        audio.chat(),
    );
    let (_, report) = with_cx(Reject, &none(), |cx| b3::response(src.clone(), cx)).unwrap();
    assert!(has(&report, "usage.reasoning_tokens", Fidelity::Lossy));
    assert!(has(&report, "usage.audio_tokens", Fidelity::Lossy));
    let (_, report) = with_cx(Reject, &none(), |cx| b5::response(src, cx)).unwrap();
    assert!(has(&report, "usage.audio_tokens", Fidelity::Lossy));
    assert!(!has(&report, "usage.reasoning_tokens", Fidelity::Lossy));
}

#[test]
fn usage_inconsistent_subsets_and_absent_counts_are_not_invented() {
    let bad = chat_body(
        json!({"role": "assistant", "content": "x"}),
        "stop",
        json!({"prompt_tokens": 10, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 20}}),
    );
    let err = with_cx(Reject, &none(), |cx| b3::response(bad, cx)).unwrap_err();
    assert_eq!(
        err,
        ResponseError::Bridge(BridgeError::Malformed {
            field: "usage".to_owned()
        })
    );
    let missing: chat::Response = parse(
        json!({"id": "i", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}]}),
    );
    let (out, _) = with_cx(Reject, &none(), |cx| b3::response(missing, cx)).unwrap();
    assert!(to_json(&out).get("usage").is_none_or(Value::is_null));
}

#[test]
fn bridge_lossy_counter_counts_response_losses() {
    use litellm_app::bridge::Bridge;
    use litellm_infra_telemetry::metrics::MetricsRegistry;

    let registry = MetricsRegistry::new(std::collections::BTreeSet::new()).unwrap();
    let src = responses_body(responses_output(), "completed", responses_usage_value());
    let (_, report) = with_cx(Reject, &none(), |cx| b4::response(src, cx)).unwrap();
    report.record(Bridge::B4, &registry);
    let text = registry.render();
    assert!(
        text.contains(
            r#"litellm_bridge_lossy_total{bridge="b4",field="reasoning.encrypted_content"} 1"#
        ),
        "{text}"
    );
    assert!(
        text.contains(
            r#"litellm_bridge_lossy_total{bridge="b4",field="usage.reasoning_tokens"} 1"#
        ),
        "{text}"
    );
}

/// Recorded rows: each reads `upstream.json` (the upstream body the adapter produced, or an
/// array of stream events) and `expect.json` (`{"output": ..., "lossy": [[field, fidelity]]}`)
/// from `fixtures/replay/bridges/<bridge>/<row>/` and compares. Without the sample the case
/// skips in `local` mode and fails in `release` and `record` mode (E-LIVE-1).
fn recorded(test: &str, bridge: &str, row: &str) {
    use litellm_test_suite::live;
    let dir = litellm_test_suite::workspace_root().join(format!(
        "tests/test_suite/fixtures/replay/bridges/{bridge}/{row}"
    ));
    let sample = dir.join("upstream.json");
    let label = format!("recorded sample: replay/bridges/{bridge}/{row}");
    let missing: Vec<&str> = [label.as_str()]
        .into_iter()
        .filter(|_| !sample.is_file())
        .collect();
    let mode = live::mode().unwrap();
    if !live::evaluate(mode, test, &missing, live::skip_log().unwrap()).unwrap() {
        return;
    }
    let read = |file: &str| -> Value {
        serde_json::from_slice(&std::fs::read(dir.join(file)).unwrap()).unwrap()
    };
    let upstream = read("upstream.json");
    let expect = read("expect.json");
    let (output, report) = match row {
        "stream" => recorded_stream(bridge, upstream),
        _ => recorded_response(bridge, upstream),
    };
    assert_eq!(output, expect["output"], "{test}");
    let want: Vec<(String, String)> = expect["lossy"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|p| {
            (
                p[0].as_str().unwrap().to_owned(),
                p[1].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    let got: Vec<(String, String)> = report
        .fields
        .iter()
        .map(|(f, fid)| (f.clone(), format!("{fid:?}").to_lowercase()))
        .collect();
    assert_eq!(got, want, "{test}");
}

fn strip_time(mut value: Value) -> Value {
    match &mut value {
        Value::Object(map) => {
            map.remove("created");
            map.remove("created_at");
            map.values_mut()
                .for_each(|member| *member = strip_time(member.take()));
        }
        Value::Array(items) => items
            .iter_mut()
            .for_each(|item| *item = strip_time(item.take())),
        _ => {}
    }
    value
}

fn recorded_stream(bridge: &str, upstream: Value) -> (Value, LossyReport) {
    let values: Vec<Value> = upstream.as_array().cloned().unwrap_or_default();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let (events, report) = runtime.block_on(async {
        match bridge {
            "b1" => {
                let out = b1_stream(values, Reject, JsonAnswer::default()).await;
                (out.json(), out.report().clone())
            }
            "b2" => {
                let out = b2_stream(values, Reject).await;
                (out.json(), out.report().clone())
            }
            "b3" => {
                let out = b3_stream(values, Reject).await;
                (out.json(), out.report().clone())
            }
            "b4" => {
                let out = b4_stream(values, Reject).await;
                (out.json(), out.report().clone())
            }
            _ => {
                let out = b5_stream(values, Reject).await;
                (out.json(), out.report().clone())
            }
        }
    });
    (strip_time(Value::Array(events)), report)
}

fn recorded_response(bridge: &str, upstream: Value) -> (Value, LossyReport) {
    let (output, report) = with_cx(Reject, &none(), |cx| match bridge {
        "b1" => {
            b1::response(parse(upstream), cx, JsonAnswer::default()).map(|(o, r)| (to_json(&o), r))
        }
        "b2" => b2::response(parse(upstream), cx).map(|(o, r)| (to_json(&o), r)),
        "b3" => b3::response(parse(upstream), cx).map(|(o, r)| (to_json(&o), r)),
        "b4" => b4::response(parse(upstream), cx).map(|(o, r)| (to_json(&o), r)),
        _ => b5::response(parse(upstream), cx).map(|(o, r)| (to_json(&o), r)),
    })
    .unwrap();
    (strip_time(output), report)
}

mod recorded_b1 {
    use super::recorded;
    macro_rules! row {
        ($($row:ident),+) => { $( #[test] fn $row() { recorded(&litellm_test_suite::test_id!(), "b1", stringify!($row)); } )+ };
    }
    row!(
        response_thinking,
        response_stop_reason,
        response_format_forced_tool,
        usage_cache,
        stream
    );
}

mod recorded_b2 {
    use super::recorded;
    macro_rules! row {
        ($($row:ident),+) => { $( #[test] fn $row() { recorded(&litellm_test_suite::test_id!(), "b2", stringify!($row)); } )+ };
    }
    row!(
        response_reasoning_item,
        response_refusal_item,
        usage_reasoning,
        stream
    );
}

mod recorded_b3 {
    use super::recorded;
    macro_rules! row {
        ($($row:ident),+) => { $( #[test] fn $row() { recorded(&litellm_test_suite::test_id!(), "b3", stringify!($row)); } )+ };
    }
    row!(
        response_reasoning_content,
        response_finish_reason,
        usage_cache,
        stream
    );
}

mod recorded_b4 {
    use super::recorded;
    macro_rules! row {
        ($($row:ident),+) => { $( #[test] fn $row() { recorded(&litellm_test_suite::test_id!(), "b4", stringify!($row)); } )+ };
    }
    row!(
        response_reasoning,
        response_tool_use_id,
        response_web_search,
        usage_reasoning,
        stream
    );
}

mod recorded_b5 {
    use super::recorded;
    macro_rules! row {
        ($($row:ident),+) => { $( #[test] fn $row() { recorded(&litellm_test_suite::test_id!(), "b5", stringify!($row)); } )+ };
    }
    row!(response_items, response_finish_reason, usage_cache, stream);
}

// Service tier changes the price, so every bridge either writes it back or records it lost.
const TIERS: [(&str, &str); 4] = [
    ("default", "default"),
    ("priority", "priority"),
    ("flex", "flex"),
    ("batch", "batch"),
];

fn tier_in_chat(tier: &str) -> chat::Response {
    let mut body = chat_body(
        json!({"role": "assistant", "content": "x"}),
        "stop",
        json!({"prompt_tokens": 1, "completion_tokens": 1}),
    );
    body.service_tier = litellm_protocol::Nullable::Value(tier.to_owned());
    body
}

fn tier_in_responses(tier: &str) -> responses::Response {
    let mut body = responses_body(
        json!([{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "x"}]}]),
        "completed",
        responses_usage_value(),
    );
    body.extra.insert("service_tier".to_owned(), json!(tier));
    body
}

fn tier_in_messages(tier: &str) -> messages::Response {
    let normalized = if tier == "default" { "standard" } else { tier };
    anthropic_response(
        json!([{"type": "text", "text": "x"}]),
        "end_turn",
        json!({"input_tokens": 1, "output_tokens": 1, "service_tier": normalized}),
    )
}

#[test]
fn service_tier_is_written_back_or_recorded_lost_in_every_target() {
    for (tier, _) in TIERS {
        let openai_ok = tier != "batch";
        let anthropic_ok = tier != "flex";

        let (out, report) = with_cx(Reject, &none(), |cx| {
            b1::response(tier_in_messages(tier), cx, JsonAnswer::default())
        })
        .unwrap();
        let want = if tier == "default" { "default" } else { tier };
        let got = to_json(&out)["service_tier"].as_str().map(str::to_owned);
        assert_eq!(got.as_deref(), openai_ok.then_some(want), "b1 {tier}");
        assert_eq!(
            has(&report, "service_tier", Fidelity::Lossy),
            !openai_ok,
            "b1 {tier}"
        );

        let (out, report) = with_cx(Reject, &none(), |cx| {
            b2::response(tier_in_responses(tier), cx)
        })
        .unwrap();
        assert_eq!(
            to_json(&out)["service_tier"].as_str(),
            openai_ok.then_some(want),
            "b2 {tier}"
        );
        assert_eq!(
            has(&report, "service_tier", Fidelity::Lossy),
            !openai_ok,
            "b2 {tier}"
        );

        let (out, report) =
            with_cx(Reject, &none(), |cx| b3::response(tier_in_chat(tier), cx)).unwrap();
        let expected = match tier {
            "default" => Some("standard"),
            "flex" => None,
            other => Some(other),
        };
        assert_eq!(
            to_json(&out)["usage"]["service_tier"].as_str(),
            expected,
            "b3 {tier}"
        );
        assert_eq!(
            has(&report, "service_tier", Fidelity::Lossy),
            !anthropic_ok,
            "b3 {tier}"
        );

        let (out, report) = with_cx(Reject, &none(), |cx| {
            b4::response(tier_in_responses(tier), cx)
        })
        .unwrap();
        assert_eq!(
            to_json(&out)["usage"]["service_tier"].as_str(),
            expected,
            "b4 {tier}"
        );
        assert_eq!(
            has(&report, "service_tier", Fidelity::Lossy),
            !anthropic_ok,
            "b4 {tier}"
        );

        let (out, report) =
            with_cx(Reject, &none(), |cx| b5::response(tier_in_chat(tier), cx)).unwrap();
        assert_eq!(
            to_json(&out)["service_tier"].as_str(),
            openai_ok.then_some(want),
            "b5 {tier}"
        );
        assert_eq!(
            has(&report, "service_tier", Fidelity::Lossy),
            !openai_ok,
            "b5 {tier}"
        );
    }
}

#[test]
fn unknown_service_tier_is_refused_not_billed_as_standard() {
    let err = with_cx(Reject, &none(), |cx| {
        b3::response(tier_in_chat("turbo"), cx)
    })
    .unwrap_err();
    assert_eq!(
        err,
        ResponseError::Bridge(BridgeError::Malformed {
            field: "service_tier".to_owned()
        })
    );
    let err = with_cx(Reject, &none(), |cx| {
        b2::response(tier_in_responses("turbo"), cx)
    })
    .unwrap_err();
    assert_eq!(
        err,
        ResponseError::Bridge(BridgeError::Malformed {
            field: "service_tier".to_owned()
        })
    );
}

#[tokio::test]
async fn service_tier_is_written_back_in_streams() {
    let usage_chunk = json!({"id": "c", "model": "m", "choices": [], "service_tier": "priority",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1}});
    let values = vec![
        json!({"id": "c", "model": "m", "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]}),
        usage_chunk,
    ];
    let events = b3_stream(values.clone(), Reject).await.json();
    let delta = events
        .iter()
        .find(|e| e["type"] == "message_delta")
        .unwrap();
    assert_eq!(delta["usage"]["service_tier"], "priority");
    let events = b5_stream(values, Reject).await.json();
    assert_eq!(
        events.last().unwrap()["response"]["service_tier"],
        "priority"
    );

    let mut resp = responses_stream();
    let last = resp.len() - 1;
    resp[last]["response"]["service_tier"] = json!("flex");
    let chunks = b2_stream(resp.clone(), Reject).await.json();
    assert!(chunks.iter().any(|c| c["service_tier"] == "flex"));
    let events = b4_stream(resp, Reject).await;
    assert!(has(events.report(), "service_tier", Fidelity::Lossy));

    let start = json!({"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "c", "content": [], "usage": {"input_tokens": 1, "output_tokens": 1, "service_tier": "priority"}}});
    let values = vec![
        start,
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}),
        json!({"type": "message_stop"}),
    ];
    let chunks = b1_stream(values, Reject, JsonAnswer::default())
        .await
        .json();
    assert!(chunks.iter().any(|c| c["service_tier"] == "priority"));
}
