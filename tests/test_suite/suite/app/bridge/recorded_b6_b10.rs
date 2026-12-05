//! Response and stream directions of B6 to B10 (§7.5.3, §7.5.5, D18). Fixtures are built from
//! the providers' documentation examples and labelled "doc example, not recorded"; the
//! `recorded_*` cases replay samples under `fixtures/replay/bridges/<bridge>/<row>/` and skip
//! (registered in the live register, E-LIVE-1) while the sample is missing.

use futures_util::{Stream, StreamExt, stream};
use litellm_app::bridge::b1::JsonAnswer;
use litellm_app::bridge::b7::{
    IdRestore, ReplyCx, ResponseError, StreamFault, Streamed, merge_fan_out,
};
use litellm_app::bridge::b10::TaskIds;
use litellm_app::bridge::{
    Bridge, BridgeError, EffortTable, Fidelity, LossyReport, ModelCaps, b6, b7, b8, b9, b10,
};
use litellm_domain::router::policy::UnsupportedPolicy::{self, Drop, Reject};
use litellm_protocol::{chat, completions, generate_content as gc, messages, responses};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::{cx, has, json as to_json, parse};

type UsageCase = (&'static str, (u64, u64), Box<dyn Fn() -> Value>);

const CREATED: u64 = 1_700_000_000;

fn with_cx<T>(
    policy: UnsupportedPolicy,
    ids: &IdRestore,
    run: impl FnOnce(&ReplyCx<'_>) -> T,
) -> T {
    with_reasoning(true, policy, ids, run)
}

fn with_reasoning<T>(
    reasoning_requested: bool,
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
        reasoning_requested,
        json_answer: JsonAnswer::default(),
    })
}

fn task() -> TaskIds<'static> {
    TaskIds {
        task_id: "task-1",
        context_id: "ctx-1",
    }
}

fn none() -> IdRestore {
    IdRestore::default()
}

// ---- doc example fixtures -------------------------------------------------------------------
// doc example, not recorded. Shapes follow
// https://platform.openai.com/docs/api-reference/chat/object,
// https://docs.anthropic.com/en/api/messages and
// https://platform.openai.com/docs/api-reference/responses/object (not re-fetched in this
// task, so the check date is the shape knowledge of 2026-11-07).

fn chat_doc() -> chat::Response {
    parse(json!({
        "id": "chatcmpl-123", "object": "chat.completion", "created": 1677652288,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "message": {"role": "assistant",
            "content": "Hello there, how may I assist you today?"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 12, "total_tokens": 21}
    }))
}

fn messages_doc() -> messages::Response {
    parse(json!({
        "id": "msg_01XFDUDYJgAACzvnptvVoYEL", "type": "message", "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}], "model": "claude-sonnet-4-5",
        "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 12, "output_tokens": 6}
    }))
}

fn responses_doc() -> responses::Response {
    parse(json!({
        "id": "resp_67ccd2bed1ec8190", "object": "response", "created_at": 1741476542,
        "status": "completed", "model": "gpt-4o-2024-08-06",
        "output": [{"type": "message", "id": "msg_67ccd2bf17f0", "status": "completed",
            "role": "assistant", "content": [{"type": "output_text", "text": "Hi", "annotations": []}]}],
        "usage": {"input_tokens": 36, "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 87, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 123}
    }))
}

fn messages_with(content: Value, stop: &str) -> messages::Response {
    parse(json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x",
        "content": content, "stop_reason": stop, "stop_sequence": null,
        "usage": {"input_tokens": 10, "output_tokens": 20}
    }))
}

// ---- B6 -------------------------------------------------------------------------------------

#[test]
fn b6_blocks_map_to_items_and_the_signature_is_reported() {
    let dst = messages_with(
        json!([
            {"type": "thinking", "thinking": "let me think", "signature": "c2lnbmF0dXJl"},
            {"type": "text", "text": "answer"},
            {"type": "tool_use", "id": "toolu_01", "name": "f", "input": {"x": 1}}
        ]),
        "tool_use",
    );
    let (resp, report) = with_cx(Reject, &none(), |cx| b6::response(dst, cx)).unwrap();
    let out = to_json(&resp);
    assert_eq!(out["status"], json!("completed"));
    assert_eq!(out["output"][0]["type"], json!("reasoning"));
    assert_eq!(
        out["output"][0]["summary"],
        json!([{"type": "summary_text", "text": "let me think"}])
    );
    assert_eq!(out["output"][1]["content"][0]["text"], json!("answer"));
    assert_eq!(out["output"][2]["call_id"], json!("toolu_01"));
    assert_eq!(out["output"][2]["arguments"], json!(r#"{"x":1}"#));
    assert!(
        !out.to_string().contains("c2lnbmF0dXJl"),
        "signature leaked: {out}"
    );
    assert!(out["output"][0].get("encrypted_content").is_none());
    assert!(has(&report, "reasoning.signature", Fidelity::Lossy));
}

#[test]
fn b6_stop_reasons_map_to_status() {
    for (stop, status, reason) in [
        ("end_turn", "completed", None),
        ("max_tokens", "incomplete", Some("max_output_tokens")),
        ("refusal", "incomplete", Some("content_filter")),
    ] {
        let dst = messages_with(json!([{"type": "text", "text": "x"}]), stop);
        let (resp, _) = with_cx(Reject, &none(), |cx| b6::response(dst, cx)).unwrap();
        let out = to_json(&resp);
        assert_eq!(out["status"], json!(status), "{stop}");
        assert_eq!(
            out["incomplete_details"]["reason"],
            json!(reason).clone(),
            "{stop}"
        );
    }
}

#[test]
fn b6_server_tool_blocks_are_never_silent() {
    let dst = || {
        messages_with(
            json!([{"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}},
                   {"type": "text", "text": "x"}]),
            "end_turn",
        )
    };
    let err = with_cx(Reject, &none(), |cx| b6::response(dst(), cx)).unwrap_err();
    assert_eq!(
        err,
        ResponseError::Bridge(BridgeError::Unsupported {
            field: "server_tool_use".to_owned()
        })
    );
    let (_, report) = with_cx(Drop, &none(), |cx| b6::response(dst(), cx)).unwrap();
    assert!(has(&report, "server_tool_use", Fidelity::Lossy));
    assert!(has(&report, "server_tool_use", Fidelity::Unsupported));
}

#[test]
fn b6_redacted_thinking_keeps_an_empty_reasoning_item() {
    let dst = messages_with(
        json!([{"type": "redacted_thinking", "data": "ZW5jcnlwdGVk"}, {"type": "text", "text": "x"}]),
        "end_turn",
    );
    let (resp, report) = with_cx(Reject, &none(), |cx| b6::response(dst, cx)).unwrap();
    let out = to_json(&resp);
    assert_eq!(out["output"][0]["type"], json!("reasoning"));
    assert_eq!(out["output"][0]["summary"], json!([]));
    assert!(!out.to_string().contains("ZW5jcnlwdGVk"));
    assert!(has(&report, "reasoning.redacted", Fidelity::Lossy));
}

// ---- B7 -------------------------------------------------------------------------------------

#[test]
fn b7_choices_text_maps_from_every_target_and_reasoning_is_lossy() {
    let (from_chat, _) = with_cx(Reject, &none(), |cx| b7::from_chat(chat_doc(), cx)).unwrap();
    let out = to_json(&from_chat);
    assert_eq!(out["object"], json!("text_completion"));
    assert_eq!(
        out["choices"][0]["text"],
        json!("Hello there, how may I assist you today?")
    );
    assert_eq!(out["choices"][0]["finish_reason"], json!("stop"));
    assert_eq!(out["usage"]["total_tokens"], json!(21));
    let (from_messages, _) =
        with_cx(Reject, &none(), |cx| b7::from_messages(messages_doc(), cx)).unwrap();
    assert_eq!(
        to_json(&from_messages)["choices"][0]["text"],
        json!("Hello!")
    );
    let (from_responses, _) = with_cx(Reject, &none(), |cx| {
        b7::from_responses(responses_doc(), cx)
    })
    .unwrap();
    assert_eq!(to_json(&from_responses)["choices"][0]["text"], json!("Hi"));

    let thinking = messages_with(
        json!([{"type": "thinking", "thinking": "hmm", "signature": "s"}, {"type": "text", "text": "ok"}]),
        "end_turn",
    );
    let (resp, report) = with_cx(Reject, &none(), |cx| b7::from_messages(thinking, cx)).unwrap();
    assert_eq!(to_json(&resp)["choices"][0]["text"], json!("ok"));
    assert!(has(&report, "reasoning", Fidelity::Lossy));
    assert!(has(&report, "reasoning.signature", Fidelity::Lossy));
}

#[test]
fn b7_finish_reasons_map() {
    for (stop, expected) in [
        ("end_turn", "stop"),
        ("max_tokens", "length"),
        ("refusal", "content_filter"),
    ] {
        let dst = messages_with(json!([{"type": "text", "text": "x"}]), stop);
        let (resp, _) = with_cx(Reject, &none(), |cx| b7::from_messages(dst, cx)).unwrap();
        assert_eq!(
            to_json(&resp)["choices"][0]["finish_reason"],
            json!(expected)
        );
    }
}

#[test]
fn b7_tool_calls_cannot_be_carried_by_a_completion() {
    let dst = || {
        messages_with(
            json!([{"type": "tool_use", "id": "t1", "name": "f", "input": {}}]),
            "tool_use",
        )
    };
    let err = with_cx(Reject, &none(), |cx| b7::from_messages(dst(), cx)).unwrap_err();
    assert_eq!(
        err,
        ResponseError::Bridge(BridgeError::Unsupported {
            field: "tool_calls".to_owned()
        })
    );
    let (_, report) = with_cx(Drop, &none(), |cx| b7::from_messages(dst(), cx)).unwrap();
    assert!(has(&report, "tool_calls", Fidelity::Lossy));
}

fn completion_part(text: &str, usage: Option<Value>) -> completions::Response {
    let mut body = json!({
        "id": "cmpl-1", "object": "text_completion", "created": 1, "model": "m",
        "choices": [{"text": text, "index": 0, "finish_reason": "stop"}]
    });
    if let (Some(usage), Some(map)) = (usage, body.as_object_mut()) {
        map.insert("usage".to_owned(), usage);
    }
    parse(body)
}

#[test]
fn b7_string_array_fans_out_in_order() {
    let usage = |p: u64, c: u64, cached: u64| {
        json!({"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c,
               "prompt_tokens_details": {"cached_tokens": cached}})
    };
    let parts = vec![
        (2, completion_part("third", Some(usage(7, 3, 1)))),
        (0, completion_part("first", Some(usage(5, 2, 0)))),
        (1, completion_part("second", Some(usage(6, 4, 2)))),
    ];
    let (merged, report) = merge_fan_out(parts).unwrap();
    let out = to_json(&merged);
    let texts: Vec<&str> = out["choices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["text"].as_str().unwrap())
        .collect();
    assert_eq!(texts, ["first", "second", "third"]);
    let indexes: Vec<u64> = out["choices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["index"].as_u64().unwrap())
        .collect();
    assert_eq!(indexes, [0, 1, 2]);
    assert_eq!(out["usage"]["prompt_tokens"], json!(18));
    assert_eq!(out["usage"]["completion_tokens"], json!(9));
    assert_eq!(out["usage"]["total_tokens"], json!(27));
    assert_eq!(
        out["usage"]["prompt_tokens_details"]["cached_tokens"],
        json!(3)
    );
    assert!(report.fields.is_empty());
}

#[test]
fn b7_fan_out_never_reports_a_partial_sum_as_the_total() {
    let with = json!({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7});
    let parts = vec![
        (0, completion_part("a", Some(with))),
        (1, completion_part("b", None)),
    ];
    let (merged, report) = merge_fan_out(parts).unwrap();
    assert!(to_json(&merged).get("usage").is_none());
    assert!(has(&report, "usage", Fidelity::Lossy));
}

#[test]
fn b7_fan_out_rejects_missing_or_duplicate_parts() {
    let gap = vec![
        (0, completion_part("a", None)),
        (2, completion_part("c", None)),
    ];
    assert_eq!(
        merge_fan_out(gap).unwrap_err(),
        BridgeError::Malformed {
            field: "part_index".to_owned()
        }
    );
    let duplicate = vec![
        (0, completion_part("a", None)),
        (0, completion_part("b", None)),
    ];
    assert!(merge_fan_out(duplicate).is_err());
    assert!(merge_fan_out(Vec::new()).is_err());
}

// ---- B8 -------------------------------------------------------------------------------------

#[test]
fn b8_parts_thought_and_function_call_map_without_a_signature() {
    let dst = messages_with(
        json!([
            {"type": "thinking", "thinking": "plan", "signature": "c2ln"},
            {"type": "text", "text": "calling"},
            {"type": "tool_use", "id": "toolu_9", "name": "get_weather", "input": {"city": "a"}}
        ]),
        "tool_use",
    );
    let (resp, report) = with_cx(Reject, &none(), |cx| b8::from_messages(dst, cx)).unwrap();
    let out = to_json(&resp);
    let parts = &out["candidates"][0]["content"]["parts"];
    assert_eq!(parts[0], json!({"text": "plan", "thought": true}));
    assert_eq!(parts[1], json!({"text": "calling"}));
    assert_eq!(
        parts[2]["functionCall"],
        json!({"id": "toolu_9", "name": "get_weather", "args": {"city": "a"}})
    );
    assert_eq!(out["candidates"][0]["finishReason"], json!("STOP"));
    assert!(!out.to_string().contains("thoughtSignature"));
    assert!(!out.to_string().contains("c2ln"));
    assert!(has(&report, "reasoning.signature", Fidelity::Lossy));
}

#[test]
fn b8_thought_parts_leave_only_when_the_request_asked_for_reasoning() {
    let dst = || {
        messages_with(
            json!([
                {"type": "thinking", "thinking": "plan", "signature": "c2ln"},
                {"type": "text", "text": "calling"},
                {"type": "tool_use", "id": "toolu_9", "name": "get_weather", "input": {"city": "a"}}
            ]),
            "tool_use",
        )
    };
    let (resp, _) =
        with_reasoning(false, Reject, &none(), |cx| b8::from_messages(dst(), cx)).unwrap();
    let out = to_json(&resp);
    let parts = &out["candidates"][0]["content"]["parts"];
    assert_eq!(parts[0], json!({"text": "calling"}));
    assert_eq!(parts[1]["functionCall"]["name"], json!("get_weather"));
    assert!(!out.to_string().contains("plan"));
    assert!(!out.to_string().contains("thought"));
    let (resp, _) =
        with_reasoning(true, Reject, &none(), |cx| b8::from_messages(dst(), cx)).unwrap();
    assert_eq!(
        to_json(&resp)["candidates"][0]["content"]["parts"][0],
        json!({"text": "plan", "thought": true})
    );
}

#[tokio::test]
async fn b8_streamed_thoughts_leave_only_when_the_request_asked_for_reasoning() {
    let chunks = || {
        feed::<chat::Chunk>(vec![
            json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "think"}, "finish_reason": null}]}),
            json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                "choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": null}]}),
            json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        ])
    };
    let silent = with_reasoning(false, Reject, &none(), |cx| {
        collect(b8::stream_from_chat(chunks(), cx))
    })
    .await;
    assert!(silent.fault.is_none());
    let text = serde_json::to_string(&silent.events).unwrap();
    assert!(text.contains("answer"), "{text}");
    assert!(!text.contains("think"), "{text}");
    assert!(!text.contains("thought"), "{text}");
    let loud = with_reasoning(true, Reject, &none(), |cx| {
        collect(b8::stream_from_chat(chunks(), cx))
    })
    .await;
    let text = serde_json::to_string(&loud.events).unwrap();
    assert!(
        text.contains(r#"{"text":"think","thought":true}"#),
        "{text}"
    );
}

#[test]
fn b8_the_request_asks_for_thoughts_only_with_include_thoughts_true() {
    let asks = |config: Value| {
        let src: gc::Request = parse(json!({
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "generationConfig": config
        }));
        b8::asks_for_thoughts(&src)
    };
    assert!(asks(json!({"thinkingConfig": {"includeThoughts": true}})));
    assert!(!asks(json!({"thinkingConfig": {"includeThoughts": false}})));
    assert!(!asks(json!({"thinkingConfig": {"thinkingBudget": 100}})));
    assert!(!asks(json!({"temperature": 0.5})));
    let bare: gc::Request =
        parse(json!({"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}));
    assert!(!b8::asks_for_thoughts(&bare));
}

#[test]
fn b8_finish_reasons_map() {
    for (stop, expected) in [
        ("max_tokens", "MAX_TOKENS"),
        ("refusal", "SAFETY"),
        ("end_turn", "STOP"),
    ] {
        let dst = messages_with(json!([{"type": "text", "text": "x"}]), stop);
        let (resp, _) = with_cx(Reject, &none(), |cx| b8::from_messages(dst, cx)).unwrap();
        assert_eq!(
            to_json(&resp)["candidates"][0]["finishReason"],
            json!(expected)
        );
    }
}

#[test]
fn b8_invalid_function_arguments_are_malformed_not_forwarded() {
    let dst = chat_with_call("not json");
    let err = with_cx(Reject, &none(), |cx| b8::from_chat(dst, cx)).unwrap_err();
    assert_eq!(
        err,
        ResponseError::Bridge(BridgeError::Malformed {
            field: "tool_calls.arguments".to_owned()
        })
    );
}

fn chat_with_call(arguments: &str) -> chat::Response {
    parse(json!({
        "id": "c1", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant",
            "content": null, "tool_calls": [{"id": "call_1", "type": "function",
                "function": {"name": "f", "arguments": arguments}}]}}]
    }))
}

// ---- B9 -------------------------------------------------------------------------------------

#[test]
fn b9_outputs_status_and_usage_come_from_the_target() {
    let dst = messages_with(
        json!([{"type": "thinking", "thinking": "t", "signature": "s"}, {"type": "text", "text": "answer"}]),
        "end_turn",
    );
    let (resp, report) = with_cx(Reject, &none(), |cx| b9::from_messages(dst, cx)).unwrap();
    let out = to_json(&resp);
    assert_eq!(out["status"], json!("completed"));
    assert_eq!(out["object"], json!("interaction"));
    assert_eq!(
        out["outputs"][0],
        json!({"type": "thought", "summary": [{"type": "text", "text": "t"}]})
    );
    assert_eq!(out["outputs"][1], json!({"type": "text", "text": "answer"}));
    assert!(!out.to_string().contains("signature"));
    assert!(has(&report, "reasoning.signature", Fidelity::Lossy));
    let pending = chat_with_call(r#"{"a":1}"#);
    let (resp, _) = with_cx(Reject, &none(), |cx| b9::from_chat(pending, cx)).unwrap();
    let out = to_json(&resp);
    assert_eq!(out["status"], json!("requires_action"));
    assert_eq!(
        out["outputs"][0],
        json!({"type": "function_call", "id": "call_1", "name": "f", "arguments": {"a": 1}})
    );
}

// ---- B10 ------------------------------------------------------------------------------------

#[test]
fn b10_task_completes_with_text_artifact_and_reports_what_it_cannot_carry() {
    let dst = messages_with(
        json!([{"type": "thinking", "thinking": "t", "signature": "s"}, {"type": "text", "text": "hi"}]),
        "end_turn",
    );
    let (out, report) =
        with_cx(Reject, &none(), |cx| b10::from_messages(dst, &task(), cx)).unwrap();
    let out = to_json(&out);
    assert_eq!(out["kind"], json!("task"));
    assert_eq!(out["status"]["state"], json!("completed"));
    assert_eq!(
        out["artifacts"][0]["parts"],
        json!([{"kind": "text", "text": "hi"}])
    );
    assert!(has(&report, "reasoning", Fidelity::Lossy));
    assert!(has(&report, "usage", Fidelity::Lossy));
}

#[test]
fn b10_refusal_fails_the_task() {
    let dst = messages_with(json!([{"type": "text", "text": "I cannot"}]), "refusal");
    let (out, _) = with_cx(Reject, &none(), |cx| b10::from_messages(dst, &task(), cx)).unwrap();
    let out = to_json(&out);
    assert_eq!(out["status"]["state"], json!("failed"));
    assert_eq!(
        out["status"]["message"]["parts"],
        json!([{"kind": "text", "text": "I cannot"}])
    );
}

#[test]
fn b10_tool_calls_cannot_be_carried() {
    let err = with_cx(Reject, &none(), |cx| {
        b10::from_chat(chat_with_call("{}"), &task(), cx)
    })
    .unwrap_err();
    assert_eq!(
        err,
        ResponseError::Bridge(BridgeError::Unsupported {
            field: "tool_calls".to_owned()
        })
    );
}

// ---- R5 on responses: unknown content is refused or reported, never dropped silently --------

fn unknown_block() -> messages::Response {
    messages_with(
        json!([{"type": "web_search_tool_result", "tool_use_id": "s", "content": []},
               {"type": "text", "text": "x"}]),
        "end_turn",
    )
}

#[test]
fn unknown_target_content_is_refused_or_counted_on_every_source() {
    let field = "web_search_tool_result";
    let refused = ResponseError::Bridge(BridgeError::Unsupported {
        field: field.to_owned(),
    });
    macro_rules! check {
        ($call:expr) => {{
            assert_eq!(
                with_cx(Reject, &none(), |cx| $call(unknown_block(), cx)).err(),
                Some(refused.clone())
            );
            let (_, report) = with_cx(Drop, &none(), |cx| $call(unknown_block(), cx)).unwrap();
            assert!(has(&report, field, Fidelity::Lossy), "{report:?}");
        }};
    }
    check!(|dst, cx: &ReplyCx<'_>| b6::response(dst, cx));
    check!(|dst, cx: &ReplyCx<'_>| b7::from_messages(dst, cx));
    check!(|dst, cx: &ReplyCx<'_>| b8::from_messages(dst, cx));
    check!(|dst, cx: &ReplyCx<'_>| b9::from_messages(dst, cx));
    check!(|dst, cx: &ReplyCx<'_>| b10::from_messages(dst, &task(), cx));
}

#[test]
fn unknown_response_fields_are_reported_as_lossy() {
    let mut dst = to_json(&chat_doc());
    dst["provider_extra"] = json!({"x": 1});
    dst["choices"][0]["message"]["annotations"] = json!([]);
    let dst: chat::Response = parse(dst);
    let (_, report) = with_cx(Reject, &none(), |cx| b8::from_chat(dst, cx)).unwrap();
    assert!(has(&report, "response.provider_extra", Fidelity::Lossy));
    assert!(has(&report, "message.annotations", Fidelity::Lossy));
}

#[test]
fn lossy_response_fields_are_counted_in_the_bridge_metric() {
    use litellm_infra_telemetry::metrics::MetricsRegistry;
    let registry = MetricsRegistry::new(std::collections::BTreeSet::new()).unwrap();
    let dst = messages_with(
        json!([{"type": "thinking", "thinking": "t", "signature": "s"}]),
        "end_turn",
    );
    let (_, report) = with_cx(Reject, &none(), |cx| b8::from_messages(dst, cx)).unwrap();
    report.record(Bridge::B8b, &registry);
    let text = registry.render();
    assert!(
        text.contains(r#"litellm_bridge_lossy_total{bridge="b8b",field="reasoning.signature"} 1"#),
        "{text}"
    );
}

#[test]
fn a_failed_target_response_is_a_classified_fault_without_its_text() {
    let failed: responses::Response = parse(json!({
        "id": "r", "model": "m", "output": [], "status": "failed",
        "error": {"code": "rate_limit_exceeded", "message": "key sk-live-SECRET is over quota"}
    }));
    let err = with_cx(Reject, &none(), |cx| b9::from_responses(failed, cx)).unwrap_err();
    assert_eq!(err, ResponseError::Upstream(StreamFault::RateLimited));
    assert!(!err.to_string().contains("SECRET"));
}

#[test]
fn responses_reasoning_item_text_maps_and_encrypted_content_is_not_leaked() {
    let dst: responses::Response = parse(json!({
        "id": "r", "model": "m", "status": "completed",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "because"}],
             "encrypted_content": "gAAAAB-ENCRYPTED"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok", "annotations": []}]}
        ]
    }));
    for_each_source(&dst, "because", "gAAAAB-ENCRYPTED");
}

fn for_each_source(dst: &responses::Response, thought: &str, secret: &str) {
    let serialized: Vec<(Value, LossyReport)> = vec![
        {
            let (o, r) =
                with_cx(Reject, &none(), |cx| b8::from_responses(dst.clone(), cx)).unwrap();
            (to_json(&o), r)
        },
        {
            let (o, r) =
                with_cx(Reject, &none(), |cx| b9::from_responses(dst.clone(), cx)).unwrap();
            (to_json(&o), r)
        },
        {
            let (o, r) =
                with_cx(Reject, &none(), |cx| b7::from_responses(dst.clone(), cx)).unwrap();
            (to_json(&o), r)
        },
        {
            let (o, r) = with_cx(Reject, &none(), |cx| {
                b10::from_responses(dst.clone(), &task(), cx)
            })
            .unwrap();
            (to_json(&o), r)
        },
    ];
    for (body, report) in &serialized {
        assert!(
            !body.to_string().contains(secret),
            "sealed content leaked: {body}"
        );
        assert!(has(report, "reasoning.encrypted_content", Fidelity::Lossy));
    }
    let gemini = &serialized[0].0;
    assert_eq!(
        gemini["candidates"][0]["content"]["parts"][0],
        json!({"text": thought, "thought": true})
    );
    assert!(serialized[1].0.to_string().contains(thought));
}

// ---- tool call ids --------------------------------------------------------------------------

#[test]
fn tool_ids_rewritten_for_the_target_come_back_as_the_client_sent_them() {
    use litellm_protocol::interactions;
    let request: interactions::Request = parse(json!({"model": "gemini-x", "input": [
        {"role": "user", "content": "go"},
        {"role": "model", "content": [{"type": "function_call", "id": "fc 1", "name": "f", "arguments": {"x": 1}}]},
        {"role": "user", "content": [{"type": "function_result", "call_id": "fc 1", "name": "f", "result": "ok"}]}
    ]}));
    let table = EffortTable::default();
    let bridge = cx(&table, ModelCaps::default(), Reject);
    let (sent, _) = b9::to_messages(&request, &bridge).unwrap();
    let rewritten = to_json(&sent)["messages"][1]["content"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_ne!(rewritten, "fc 1");

    let ids = IdRestore::new(["fc 1"]).unwrap();
    let dst = messages_with(
        json!([{"type": "tool_use", "id": rewritten, "name": "f", "input": {}}]),
        "tool_use",
    );
    let (resp, _) = with_cx(Reject, &ids, |cx| b9::from_messages(dst.clone(), cx)).unwrap();
    let out = to_json(&resp);
    assert_eq!(out["outputs"][0]["id"], json!("fc 1"));
    assert!(!out.to_string().contains(&rewritten));
    let (resp, _) = with_cx(Reject, &ids, |cx| b8::from_messages(dst, cx)).unwrap();
    assert_eq!(
        to_json(&resp)["candidates"][0]["content"]["parts"][0]["functionCall"]["id"],
        json!("fc 1")
    );
}

#[test]
fn responses_function_call_uses_the_call_id_never_the_item_id() {
    let dst: responses::Response = parse(json!({
        "id": "r", "model": "m", "status": "completed",
        "output": [{"type": "function_call", "id": "fc_INTERNAL", "call_id": "call_pub", "name": "f", "arguments": "{}"}]
    }));
    let (resp, _) = with_cx(Reject, &none(), |cx| b8::from_responses(dst, cx)).unwrap();
    let out = to_json(&resp).to_string();
    assert!(out.contains("call_pub"));
    assert!(!out.contains("fc_INTERNAL"));
}

// ---- usage ----------------------------------------------------------------------------------

fn gemini_totals(resp: &gc::Response) -> (u64, u64, u64) {
    let usage = resp.usage_metadata.clone().unwrap();
    let output = usage.candidates_token_count.unwrap() + usage.thoughts_token_count.unwrap_or(0);
    (
        usage.prompt_token_count.unwrap(),
        output,
        usage.total_token_count.unwrap(),
    )
}

#[test]
fn usage_totals_are_preserved_across_protocols() {
    let chat_dst = |extra: Value| -> chat::Response {
        let mut body = to_json(&chat_doc());
        body["usage"] = extra;
        parse(body)
    };
    let cases: Vec<UsageCase> = vec![
        (
            "chat",
            (100, 50),
            Box::new(|| {
                json!({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
            "prompt_tokens_details": {"cached_tokens": 30, "audio_tokens": 10},
            "completion_tokens_details": {"reasoning_tokens": 20, "audio_tokens": 5}})
            }),
        ),
        (
            "chat-missing-total",
            (7, 3),
            Box::new(|| json!({"prompt_tokens": 7, "completion_tokens": 3})),
        ),
    ];
    for (name, (input, output), usage) in cases {
        let (gem, _) = with_cx(Reject, &none(), |cx| b8::from_chat(chat_dst(usage()), cx)).unwrap();
        assert_eq!(
            gemini_totals(&gem),
            (input, output, input + output),
            "{name} gemini"
        );
        let (int, _) = with_cx(Reject, &none(), |cx| b9::from_chat(chat_dst(usage()), cx)).unwrap();
        let u = int.usage.unwrap();
        assert_eq!(u.total_input_tokens, Some(input), "{name} interactions");
        assert_eq!(
            u.total_output_tokens.unwrap() + u.total_thought_tokens.unwrap(),
            output,
            "{name}"
        );
        assert_eq!(u.total_tokens, Some(input + output));
        let (cmp, _) = with_cx(Reject, &none(), |cx| b7::from_chat(chat_dst(usage()), cx)).unwrap();
        let u = cmp.usage.unwrap();
        assert_eq!(
            (u.prompt_tokens, u.completion_tokens),
            (Some(input), Some(output)),
            "{name}"
        );
    }
}

#[test]
fn messages_usage_folds_cache_into_the_input_without_losing_a_token() {
    let mut dst = messages_with(json!([{"type": "text", "text": "x"}]), "end_turn");
    dst.usage = parse::<messages::Usage>(json!({
        "input_tokens": 70, "cache_read_input_tokens": 30, "cache_creation_input_tokens": 5,
        "output_tokens": 50
    }))
    .into();
    let (resp, report) = with_cx(Reject, &none(), |cx| b6::response(dst.clone(), cx)).unwrap();
    let usage = to_json(&resp)["usage"].clone();
    assert_eq!(usage["input_tokens"], json!(105));
    assert_eq!(usage["input_tokens_details"]["cached_tokens"], json!(30));
    assert_eq!(usage["output_tokens"], json!(50));
    assert_eq!(usage["total_tokens"], json!(155));
    assert!(has(
        &report,
        "usage.cache_creation_input_tokens",
        Fidelity::Lossy
    ));
    let (gem, _) = with_cx(Reject, &none(), |cx| b8::from_messages(dst, cx)).unwrap();
    assert_eq!(gemini_totals(&gem), (105, 50, 155));
}

#[test]
fn responses_usage_keeps_reasoning_inside_the_output_total() {
    let dst = responses_doc();
    let (gem, _) = with_cx(Reject, &none(), |cx| b8::from_responses(dst, cx)).unwrap();
    assert_eq!(gemini_totals(&gem), (36, 87, 123));
}

#[test]
fn inconsistent_usage_fails_closed() {
    let mut body = to_json(&chat_doc());
    body["usage"] = json!({"prompt_tokens": 5, "completion_tokens": 3,
        "prompt_tokens_details": {"cached_tokens": 9}});
    let dst: chat::Response = parse(body);
    let err = with_cx(Reject, &none(), |cx| b8::from_chat(dst, cx)).unwrap_err();
    assert_eq!(
        err,
        ResponseError::Bridge(BridgeError::Malformed {
            field: "usage".to_owned()
        })
    );
}

// ---- streams --------------------------------------------------------------------------------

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

fn messages_stream(content: Vec<Value>, stop: &str) -> Vec<Value> {
    let mut events = vec![
        json!({"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
            "model": "claude-x", "content": [], "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": 25, "cache_read_input_tokens": 5, "output_tokens": 1}}}),
        json!({"type": "ping"}),
    ];
    events.extend(content);
    events.extend([
        json!({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": null},
            "usage": {"output_tokens": 15}}),
        json!({"type": "message_stop"}),
    ]);
    events
}

fn text_blocks() -> Vec<Value> {
    vec![
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}}),
        json!({"type": "content_block_stop", "index": 0}),
    ]
}

fn thinking_blocks() -> Vec<Value> {
    vec![
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "think"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIGSIG"}}),
        json!({"type": "content_block_stop", "index": 0}),
    ]
}

fn kinds(events: &[responses::StreamEvent]) -> Vec<&str> {
    events.iter().map(|event| event.kind.as_str()).collect()
}

#[tokio::test]
async fn b6_stream_orders_events_and_ends_with_usage() {
    let dst = feed::<messages::StreamEvent>(messages_stream(text_blocks(), "end_turn"));
    let out = with_cx(Reject, &none(), |cx| collect(b6::stream(dst, cx))).await;
    assert!(out.fault.is_none());
    assert_eq!(
        kinds(&out.events),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed"
        ]
    );
    let sequence: Vec<u64> = out
        .events
        .iter()
        .map(|e| e.data["sequence_number"].as_u64().unwrap())
        .collect();
    assert!(
        sequence.windows(2).all(|pair| pair[1] == pair[0] + 1),
        "{sequence:?}"
    );
    let done = out.events.last().unwrap();
    assert_eq!(
        done.data["response"]["output"][0]["content"][0]["text"],
        json!("Hello")
    );
    let usage = &done.data["response"]["usage"];
    assert_eq!(usage["input_tokens"], json!(30));
    assert_eq!(usage["output_tokens"], json!(15));
    assert_eq!(usage["input_tokens_details"]["cached_tokens"], json!(5));
    assert!(out.report.is_some());
}

#[tokio::test]
async fn b6_stream_tool_call_keeps_arguments_and_status() {
    let blocks = vec![
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"a\":"}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "1}"}}),
        json!({"type": "content_block_stop", "index": 0}),
    ];
    let dst = feed::<messages::StreamEvent>(messages_stream(blocks, "tool_use"));
    let out = with_cx(Reject, &none(), |cx| collect(b6::stream(dst, cx))).await;
    let done = out.events.last().unwrap();
    assert_eq!(done.kind, "response.completed");
    let item = &done.data["response"]["output"][0];
    assert_eq!(item["call_id"], json!("toolu_1"));
    assert_eq!(item["arguments"], json!("{\"a\":1}"));
}

#[tokio::test]
async fn stream_reasoning_maps_across() {
    let chat_chunks = vec![
        json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "think"}, "finish_reason": null}]}),
        json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
    ];
    let responses_events = vec![
        json!({"type": "response.created", "response": {"id": "r", "model": "m"}}),
        json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "rs"}}),
        json!({"type": "response.reasoning_summary_text.delta", "output_index": 0, "delta": "think"}),
        json!({"type": "response.output_item.done", "output_index": 0,
            "item": {"type": "reasoning", "id": "rs", "encrypted_content": "SIGSIG"}}),
        json!({"type": "response.completed", "response": {"id": "r", "status": "completed"}}),
    ];
    let messages_events = messages_stream(thinking_blocks(), "end_turn");
    macro_rules! gemini {
        ($input:expr, $f:path) => {{
            let out = with_cx(Reject, &none(), |cx| collect($f($input, cx))).await;
            assert!(out.fault.is_none());
            let text = serde_json::to_string(&out.events).unwrap();
            assert!(
                text.contains(r#"{"text":"think","thought":true}"#),
                "{text}"
            );
            assert!(!text.contains("SIGSIG"), "sealed content leaked: {text}");
            out.report.unwrap()
        }};
    }
    gemini!(
        feed::<chat::Chunk>(chat_chunks.clone()),
        b8::stream_from_chat
    );
    let report = gemini!(
        feed::<messages::StreamEvent>(messages_events.clone()),
        b8::stream_from_messages
    );
    assert!(has(&report, "reasoning.signature", Fidelity::Lossy));
    let report = gemini!(
        feed::<responses::StreamEvent>(responses_events.clone()),
        b8::stream_from_responses
    );
    assert!(has(&report, "reasoning.encrypted_content", Fidelity::Lossy));

    let out = with_cx(Reject, &none(), |cx| {
        collect(b6::stream(
            feed::<messages::StreamEvent>(messages_events.clone()),
            cx,
        ))
    })
    .await;
    let reasoning: Vec<&str> = out
        .events
        .iter()
        .filter(|e| e.kind == "response.reasoning_summary_text.delta")
        .map(|e| e.data["delta"].as_str().unwrap())
        .collect();
    assert_eq!(reasoning, ["think"]);
    assert!(
        !serde_json::to_string(&out.events)
            .unwrap()
            .contains("SIGSIG")
    );

    let out = with_cx(Reject, &none(), |cx| {
        collect(b9::stream_from_chat(
            feed::<chat::Chunk>(chat_chunks.clone()),
            cx,
        ))
    })
    .await;
    assert!(
        serde_json::to_string(&out.events)
            .unwrap()
            .contains(r#""text":"think""#)
    );
    let out = with_cx(Reject, &none(), |cx| {
        collect(b7::stream_from_chat(feed::<chat::Chunk>(chat_chunks), cx))
    })
    .await;
    assert!(has(&out.report.unwrap(), "reasoning", Fidelity::Lossy));
}

#[tokio::test]
async fn stream_cut_midway_ends_with_truncated_after_the_report() {
    let mut events = messages_stream(text_blocks(), "end_turn");
    events.truncate(4);
    let out = with_cx(Reject, &none(), |cx| {
        collect(b8::stream_from_messages(
            feed::<messages::StreamEvent>(events),
            cx,
        ))
    })
    .await;
    assert_eq!(out.fault, Some(StreamFault::Truncated));
    assert!(out.report.is_some());
    assert!(
        !out.events.is_empty(),
        "text before the cut is still delivered"
    );
}

#[tokio::test]
async fn empty_stream_is_a_fault_on_every_source() {
    macro_rules! empty {
        ($f:expr) => {{
            let out = with_cx(Reject, &none(), |cx| {
                collect($f(
                    stream::empty::<Result<messages::StreamEvent, StreamFault>>(),
                    cx,
                ))
            })
            .await;
            assert_eq!(out.fault, Some(StreamFault::Truncated));
            assert!(out.events.is_empty());
        }};
    }
    empty!(|s, cx: &ReplyCx<'_>| b6::stream(s, cx));
    empty!(|s, cx: &ReplyCx<'_>| b7::stream_from_messages(s, cx));
    empty!(|s, cx: &ReplyCx<'_>| b8::stream_from_messages(s, cx));
    empty!(|s, cx: &ReplyCx<'_>| b9::stream_from_messages(s, cx));
    empty!(|s, cx: &ReplyCx<'_>| b10::stream_from_messages(s, &task(), cx));
}

#[tokio::test]
async fn upstream_error_events_become_classified_faults_without_their_text() {
    let secret = "sk-live-UPSTREAM-SECRET at 10.0.0.7";
    let mut events = messages_stream(text_blocks(), "end_turn");
    events.truncate(3);
    events.push(json!({"type": "error", "error": {"type": "overloaded_error", "message": secret}}));
    let out = with_cx(Reject, &none(), |cx| {
        collect(b8::stream_from_messages(
            feed::<messages::StreamEvent>(events),
            cx,
        ))
    })
    .await;
    let fault = out.fault.unwrap();
    assert_eq!(fault, StreamFault::Overloaded);
    assert!(!fault.to_string().contains("SECRET"));
    assert!(
        !serde_json::to_string(&out.events)
            .unwrap()
            .contains("SECRET")
    );

    let chat_error = vec![json!({"error": {"type": "invalid_request_error", "message": secret}})];
    let out = with_cx(Reject, &none(), |cx| {
        collect(b7::stream_from_chat(feed::<chat::Chunk>(chat_error), cx))
    })
    .await;
    assert_eq!(out.fault, Some(StreamFault::InvalidRequest));

    let failed = vec![
        json!({"type": "response.created", "response": {"id": "r", "model": "m"}}),
        json!({"type": "response.failed", "response": {"id": "r", "error": {"code": "server_error", "message": secret}}}),
    ];
    let out = with_cx(Reject, &none(), |cx| {
        collect(b9::stream_from_responses(
            feed::<responses::StreamEvent>(failed),
            cx,
        ))
    })
    .await;
    assert_eq!(out.fault, Some(StreamFault::Upstream));
    assert!(
        !serde_json::to_string(&out.events)
            .unwrap()
            .contains("SECRET")
    );
}

#[tokio::test]
async fn a_transport_fault_in_the_input_ends_the_output_the_same_way() {
    let input = stream::iter(vec![
        Ok(parse::<messages::StreamEvent>(
            messages_stream(Vec::new(), "end_turn").remove(0),
        )),
        Err(StreamFault::Truncated),
    ]);
    let out = with_cx(Reject, &none(), |cx| collect(b6::stream(input, cx))).await;
    assert_eq!(out.fault, Some(StreamFault::Truncated));
    assert!(out.report.is_some());
}

#[tokio::test]
async fn unknown_stream_content_is_refused_or_counted() {
    let events = || {
        messages_stream(
            vec![
                json!({"type": "content_block_start", "index": 0,
                "content_block": {"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}}}),
                json!({"type": "content_block_stop", "index": 0}),
            ],
            "end_turn",
        )
    };
    let out = with_cx(Reject, &none(), |cx| {
        collect(b8::stream_from_messages(
            feed::<messages::StreamEvent>(events()),
            cx,
        ))
    })
    .await;
    assert_eq!(out.fault, Some(StreamFault::Unsupported));
    let out = with_cx(Drop, &none(), |cx| {
        collect(b8::stream_from_messages(
            feed::<messages::StreamEvent>(events()),
            cx,
        ))
    })
    .await;
    assert!(out.fault.is_none());
    assert!(has(
        &out.report.unwrap(),
        "server_tool_use",
        Fidelity::Lossy
    ));

    let unknown = vec![
        json!({"type": "response.created", "response": {"id": "r", "model": "m"}}),
        json!({"type": "response.web_search_call.in_progress", "output_index": 0}),
    ];
    let out = with_cx(Reject, &none(), |cx| {
        collect(b8::stream_from_responses(
            feed::<responses::StreamEvent>(unknown),
            cx,
        ))
    })
    .await;
    assert_eq!(out.fault, Some(StreamFault::Unsupported));
}

#[tokio::test]
async fn stream_tool_call_ids_are_restored_and_arguments_joined() {
    let ids = IdRestore::new(["fc 1"]).unwrap();
    let rewritten = {
        let request: litellm_protocol::interactions::Request = parse(
            json!({"model": "m", "input": [
                {"role": "model", "content": [{"type": "function_call", "id": "fc 1", "name": "f", "arguments": {}}]},
                {"role": "user", "content": [{"type": "function_result", "call_id": "fc 1", "name": "f", "result": "ok"}]}
            ]}),
        );
        let table = EffortTable::default();
        let bridge = cx(&table, ModelCaps::default(), Reject);
        let (sent, _) = b9::to_messages(&request, &bridge).unwrap();
        to_json(&sent)["messages"][0]["content"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let blocks = vec![
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": rewritten, "name": "f", "input": {}}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"a\""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": ":1}"}}),
        json!({"type": "content_block_stop", "index": 0}),
    ];
    let dst = feed::<messages::StreamEvent>(messages_stream(blocks, "tool_use"));
    let out = with_cx(Reject, &ids, |cx| {
        collect(b8::stream_from_messages(dst, cx))
    })
    .await;
    let last = to_json(out.events.last().unwrap());
    assert_eq!(
        last["candidates"][0]["content"]["parts"][0]["functionCall"],
        json!({"id": "fc 1", "name": "f", "args": {"a": 1}})
    );
    assert!(!last.to_string().contains(&rewritten));
}

#[tokio::test]
async fn b7_stream_text_finish_and_usage_chunks() {
    let chunks = vec![
        json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "He"}, "finish_reason": null}]}),
        json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": {"content": "llo"}, "finish_reason": null}]}),
        json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}),
        json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}}),
    ];
    let out = with_cx(Reject, &none(), |cx| {
        collect(b7::stream_from_chat(feed::<chat::Chunk>(chunks), cx))
    })
    .await;
    assert!(out.fault.is_none());
    let events: Vec<Value> = out.events.iter().map(to_json).collect();
    let text: String = events
        .iter()
        .filter_map(|e| e["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(text, "Hello");
    assert_eq!(
        events[events.len() - 2]["choices"][0]["finish_reason"],
        json!("length")
    );
    assert_eq!(events[events.len() - 1]["usage"]["total_tokens"], json!(6));
    assert_eq!(events[0]["object"], json!("text_completion"));
}

#[tokio::test]
async fn b10_stream_emits_status_and_artifact_updates() {
    let dst = feed::<messages::StreamEvent>(messages_stream(text_blocks(), "end_turn"));
    let out = with_cx(Reject, &none(), |cx| {
        collect(b10::stream_from_messages(dst, &task(), cx))
    })
    .await;
    let events: Vec<Value> = out
        .events
        .iter()
        .map(|e| serde_json::to_value(e).unwrap())
        .collect();
    let kinds: Vec<&str> = events.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    assert_eq!(
        kinds,
        [
            "status-update",
            "artifact-update",
            "artifact-update",
            "status-update"
        ]
    );
    assert_eq!(events[0]["status"]["state"], json!("working"));
    assert_eq!(events[1]["append"], json!(false));
    assert_eq!(events[1]["lastChunk"], json!(false));
    assert_eq!(events[2]["append"], json!(true));
    assert_eq!(events[2]["lastChunk"], json!(true));
    assert_eq!(events[3]["status"]["state"], json!("completed"));
    assert_eq!(events[3]["final"], json!(true));
    assert!(has(&out.report.unwrap(), "usage", Fidelity::Lossy));
}

#[tokio::test]
async fn b9_stream_events_carry_text_thought_and_usage() {
    let mut blocks = thinking_blocks();
    blocks.extend(vec![
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ok"}}),
        json!({"type": "content_block_stop", "index": 1}),
    ]);
    let dst = feed::<messages::StreamEvent>(messages_stream(blocks, "end_turn"));
    let out = with_cx(Reject, &none(), |cx| {
        collect(b9::stream_from_messages(dst, cx))
    })
    .await;
    let kinds: Vec<&str> = out.events.iter().map(|e| e.kind.as_str()).collect();
    assert_eq!(kinds.first(), Some(&"interaction.created"));
    assert_eq!(kinds.last(), Some(&"interaction.completed"));
    assert_eq!(kinds.iter().filter(|k| **k == "step.start").count(), 2);
    assert_eq!(kinds.iter().filter(|k| **k == "step.stop").count(), 2);
    let done = out.events.last().unwrap();
    assert_eq!(done.status.as_deref(), Some("completed"));
    let usage = done.usage.clone().unwrap();
    assert_eq!(usage.total_input_tokens, Some(30));
    assert_eq!(usage.total_tokens, Some(45));
}

// ---- recorded rows (E-LIVE-1) ---------------------------------------------------------------

fn recorded(test: &str, bridge: &str, row: &str) -> Option<std::path::PathBuf> {
    use litellm_test_suite::{live, workspace_root};
    let dir = workspace_root()
        .join("tests/test_suite/fixtures/replay/bridges")
        .join(bridge)
        .join(row);
    if dir.join("dst.json").is_file() {
        return Some(dir);
    }
    let missing = format!("recorded sample: replay/bridges/{bridge}/{row}");
    let mode = live::mode().unwrap();
    live::evaluate(mode, test, &[&missing], live::skip_log().unwrap()).unwrap();
    None
}

fn replay(test: &str, bridge: &str, row: &str, convert: impl Fn(Value) -> (Value, LossyReport)) {
    let Some(dir) = recorded(test, bridge, row) else {
        return;
    };
    let read = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(dir.join(name)).unwrap()).unwrap()
    };
    let (body, report) = convert(read("dst.json"));
    assert_eq!(body, read("expect.json"), "{test}");
    let wanted: Vec<String> = serde_json::from_value(read("expect-lossy.json")).unwrap();
    let mut seen: Vec<String> = report.lossy().map(str::to_owned).collect();
    seen.sort();
    assert_eq!(seen, wanted, "{test} lossy fields");
}

fn run_b6(dst: Value) -> (Value, LossyReport) {
    let (out, report) = with_cx(Reject, &none(), |cx| b6::response(parse(dst), cx)).unwrap();
    (to_json(&out), report)
}

fn run_b7(dst: Value) -> (Value, LossyReport) {
    let (out, report) = with_cx(Reject, &none(), |cx| b7::from_chat(parse(dst), cx)).unwrap();
    (to_json(&out), report)
}

fn run_b8(dst: Value) -> (Value, LossyReport) {
    let (out, report) = with_cx(Reject, &none(), |cx| b8::from_messages(parse(dst), cx)).unwrap();
    (to_json(&out), report)
}

fn run_b9(dst: Value) -> (Value, LossyReport) {
    let (out, report) = with_cx(Reject, &none(), |cx| b9::from_messages(parse(dst), cx)).unwrap();
    (to_json(&out), report)
}

fn run_b10(dst: Value) -> (Value, LossyReport) {
    let (out, report) = with_cx(Reject, &none(), |cx| {
        b10::from_messages(parse(dst), &task(), cx)
    })
    .unwrap();
    (to_json(&out), report)
}

#[test]
fn recorded_b6_thinking_to_reasoning() {
    replay(
        "bridge::recorded::b6_thinking_to_reasoning",
        "b6",
        "thinking_to_reasoning",
        run_b6,
    );
}

#[test]
fn recorded_b6_encrypted_content_reasoning() {
    replay(
        "bridge::recorded::b6_encrypted_content_reasoning",
        "b6",
        "encrypted_content_reasoning",
        run_b6,
    );
}

#[test]
fn recorded_b7_choices_text() {
    replay(
        "bridge::recorded::b7_choices_text",
        "b7a",
        "choices_text",
        run_b7,
    );
}

#[test]
fn recorded_b7_string_array_fans_out_in_order() {
    replay(
        "bridge::recorded::b7_string_array_fans_out_in_order",
        "b7a",
        "fan_out",
        run_b7,
    );
}

#[test]
fn recorded_b8_thought_signature_not_produced() {
    replay(
        "bridge::recorded::b8_thought_signature_not_produced",
        "b8b",
        "thought_signature",
        run_b8,
    );
}

#[test]
fn recorded_b8_usage_metadata() {
    replay(
        "bridge::recorded::b8_usage_metadata",
        "b8b",
        "usage_metadata",
        run_b8,
    );
}

#[test]
fn recorded_b9_outputs_from_target() {
    replay(
        "bridge::recorded::b9_outputs_from_target",
        "b9b",
        "outputs",
        run_b9,
    );
}

#[test]
fn recorded_b10_message_stream_events() {
    replay(
        "bridge::recorded::b10_message_stream_events",
        "b10b",
        "message_send",
        run_b10,
    );
}

// ---- service tier and untracked metadata ----------------------------------------------------

fn messages_on_tier(tier: &str) -> messages::Response {
    parse(json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x",
        "content": [{"type": "text", "text": "x"}], "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 10, "output_tokens": 20, "service_tier": tier}
    }))
}

#[test]
fn b6_service_tier_reaches_the_responses_body_under_its_openai_name() {
    for (tier, carried) in [("standard", "default"), ("priority", "priority")] {
        let (resp, report) = with_cx(Reject, &none(), |cx| {
            b6::response(messages_on_tier(tier), cx)
        })
        .unwrap();
        assert_eq!(to_json(&resp)["service_tier"], json!(carried), "{tier}");
        assert!(
            !has(&report, "service_tier", Fidelity::Lossy),
            "{tier}: {report:?}"
        );
    }
}

#[test]
fn b6_a_tier_responses_has_no_name_for_is_lossy_not_dropped_silently() {
    let (resp, report) = with_cx(Reject, &none(), |cx| {
        b6::response(messages_on_tier("batch"), cx)
    })
    .unwrap();
    assert!(to_json(&resp).get("service_tier").is_none());
    assert!(has(&report, "service_tier", Fidelity::Lossy));
}

#[test]
fn an_unknown_tier_is_refused_instead_of_billed_as_standard() {
    let err = with_cx(Reject, &none(), |cx| {
        b6::response(messages_on_tier("scale-x"), cx)
    })
    .unwrap_err();
    assert_eq!(
        err,
        ResponseError::Bridge(BridgeError::Malformed {
            field: "service_tier".to_owned()
        })
    );
}

#[test]
fn sources_without_a_tier_field_report_it_for_every_target() {
    let tiered_chat = || {
        let mut body = to_json(&chat_doc());
        body["service_tier"] = json!("flex");
        parse::<chat::Response>(body)
    };
    let tiered_responses = || {
        let mut body = to_json(&responses_doc());
        body["service_tier"] = json!("priority");
        parse::<responses::Response>(body)
    };
    let reports = [
        with_cx(Reject, &none(), |cx| b8::from_chat(tiered_chat(), cx))
            .unwrap()
            .1,
        with_cx(Reject, &none(), |cx| b9::from_chat(tiered_chat(), cx))
            .unwrap()
            .1,
        with_cx(Reject, &none(), |cx| b7::from_chat(tiered_chat(), cx))
            .unwrap()
            .1,
        with_cx(Reject, &none(), |cx| {
            b8::from_responses(tiered_responses(), cx)
        })
        .unwrap()
        .1,
        with_cx(Reject, &none(), |cx| {
            b9::from_messages(messages_on_tier("priority"), cx)
        })
        .unwrap()
        .1,
        with_cx(Reject, &none(), |cx| {
            b7::from_messages(messages_on_tier("batch"), cx)
        })
        .unwrap()
        .1,
    ];
    for report in reports {
        assert!(has(&report, "service_tier", Fidelity::Lossy), "{report:?}");
    }
    let (_, untiered) = with_cx(Reject, &none(), |cx| b8::from_chat(chat_doc(), cx)).unwrap();
    assert!(!has(&untiered, "service_tier", Fidelity::Lossy));
}

#[test]
fn an_unknown_chat_or_responses_tier_is_refused() {
    let mut body = to_json(&chat_doc());
    body["service_tier"] = json!("turbo");
    let err = with_cx(Reject, &none(), |cx| b8::from_chat(parse(body), cx)).unwrap_err();
    assert_eq!(
        err,
        ResponseError::Bridge(BridgeError::Malformed {
            field: "service_tier".to_owned()
        })
    );
    let mut body = to_json(&responses_doc());
    body["service_tier"] = json!("turbo");
    assert!(with_cx(Reject, &none(), |cx| b8::from_responses(parse(body), cx)).is_err());
}

#[tokio::test]
async fn b6_stream_carries_the_tier_of_the_final_usage() {
    let mut events = messages_stream(text_blocks(), "end_turn");
    let delta = events.len() - 2;
    events[delta]["usage"] = json!({"output_tokens": 15, "service_tier": "priority"});
    let dst = feed::<messages::StreamEvent>(events);
    let out = with_cx(Reject, &none(), |cx| collect(b6::stream(dst, cx))).await;
    let done = out.events.last().unwrap();
    assert_eq!(done.data["response"]["service_tier"], json!("priority"));
    assert!(!has(&out.report.unwrap(), "service_tier", Fidelity::Lossy));
}

#[tokio::test]
async fn chat_and_responses_streams_read_the_tier() {
    let chunks = vec![
        json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "service_tier": "flex",
            "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]}),
        json!({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}),
    ];
    let out = with_cx(Reject, &none(), |cx| {
        collect(b8::stream_from_chat(feed::<chat::Chunk>(chunks), cx))
    })
    .await;
    assert!(has(&out.report.unwrap(), "service_tier", Fidelity::Lossy));
    let events = vec![
        json!({"type": "response.created", "response": {"id": "r", "model": "m", "service_tier": "auto"}}),
        json!({"type": "response.completed", "response": {"id": "r", "status": "completed",
            "service_tier": "priority", "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
    ];
    let out = with_cx(Reject, &none(), |cx| {
        collect(b8::stream_from_responses(
            feed::<responses::StreamEvent>(events),
            cx,
        ))
    })
    .await;
    assert!(has(&out.report.unwrap(), "service_tier", Fidelity::Lossy));
}

#[test]
fn system_fingerprint_is_the_only_untracked_metadata() {
    let mut body = to_json(&chat_doc());
    body["system_fingerprint"] = json!("fp_44709d6fcb");
    let (_, report) = with_cx(Reject, &none(), |cx| b8::from_chat(parse(body), cx)).unwrap();
    assert!(report.fields.is_empty(), "{report:?}");
    let mut body = to_json(&messages_doc());
    body["system_fingerprint"] = json!("fp_1");
    body["provider_extra"] = json!(1);
    let (_, report) = with_cx(Reject, &none(), |cx| b8::from_messages(parse(body), cx)).unwrap();
    assert!(!has(
        &report,
        "response.system_fingerprint",
        Fidelity::Lossy
    ));
    assert!(has(&report, "response.provider_extra", Fidelity::Lossy));
}

// ---- every tier reader treats a non-string tier as malformed ---------------------------------

fn malformed_tier() -> ResponseError {
    ResponseError::Bridge(BridgeError::Malformed {
        field: "service_tier".to_owned(),
    })
}

fn tier_values() -> Vec<(Value, bool)> {
    vec![
        (json!("priority"), true),
        (json!("turbo"), false),
        (json!(1), false),
        (json!({"name": "priority"}), false),
        (json!(["priority"]), false),
    ]
}

#[test]
fn tier_of_the_wrong_type_is_malformed_in_every_body_reader() {
    for (value, accepted) in tier_values() {
        let mut messages_body = to_json(&messages_doc());
        messages_body["usage"]["service_tier"] = value.clone();
        let got = with_cx(Reject, &none(), |cx| b6::response(parse(messages_body), cx));
        assert_eq!(got.is_ok(), accepted, "messages {value}");
        if !accepted {
            assert_eq!(got.unwrap_err(), malformed_tier(), "messages {value}");
        }
        let mut responses_body = to_json(&responses_doc());
        responses_body["service_tier"] = value.clone();
        let got = with_cx(Reject, &none(), |cx| {
            b8::from_responses(parse(responses_body), cx)
        });
        assert_eq!(got.is_ok(), accepted, "responses {value}");
        if !accepted {
            assert_eq!(got.unwrap_err(), malformed_tier(), "responses {value}");
        }
    }
    for null_or_missing in [json!(null), Value::Null] {
        let mut body = to_json(&responses_doc());
        body["service_tier"] = null_or_missing;
        let (_, report) =
            with_cx(Reject, &none(), |cx| b8::from_responses(parse(body), cx)).unwrap();
        assert!(!has(&report, "service_tier", Fidelity::Lossy));
    }
    let (_, report) = with_cx(Reject, &none(), |cx| {
        b8::from_responses(responses_doc(), cx)
    })
    .unwrap();
    assert!(!has(&report, "service_tier", Fidelity::Lossy));
}

#[tokio::test]
async fn tier_of_the_wrong_type_is_a_malformed_fault_in_every_stream_reader() {
    for (value, accepted) in tier_values() {
        let mut events = messages_stream(text_blocks(), "end_turn");
        let delta = events.len() - 2;
        events[delta]["usage"] = json!({"output_tokens": 15, "service_tier": value.clone()});
        let dst = feed::<messages::StreamEvent>(events);
        let out = with_cx(Reject, &none(), |cx| collect(b6::stream(dst, cx))).await;
        assert_eq!(out.fault.is_none(), accepted, "messages stream {value}");
        if !accepted {
            assert_eq!(
                out.fault,
                Some(StreamFault::Malformed),
                "messages stream {value}"
            );
        }
        let events = vec![
            json!({"type": "response.created", "response": {"id": "r", "model": "m"}}),
            json!({"type": "response.completed", "response": {"id": "r", "status": "completed",
                "service_tier": value.clone(),
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
        ];
        let dst = feed::<responses::StreamEvent>(events);
        let out = with_cx(Reject, &none(), |cx| {
            collect(b8::stream_from_responses(dst, cx))
        })
        .await;
        assert_eq!(out.fault.is_none(), accepted, "responses stream {value}");
        if !accepted {
            assert_eq!(
                out.fault,
                Some(StreamFault::Malformed),
                "responses stream {value}"
            );
        }
    }
}

// ---- the streams of a string-array prompt's parts, merged in part order (UD-36) ----

mod fan_out_stream {
    use litellm_app::bridge::b7::{FanOutStreamError, FanOutStreamMerge};
    use litellm_protocol::completions;
    use serde_json::{Value, json};

    fn chunk(id: &str, index: u32, text: &str) -> completions::Chunk {
        serde_json::from_value(json!({
            "id": id, "object": "text_completion", "created": 7, "model": "m",
            "choices": [{ "text": text, "index": index, "finish_reason": null }],
        }))
        .unwrap()
    }

    fn usage(id: &str, prompt: u64, completion: u64) -> completions::Chunk {
        serde_json::from_value(json!({
            "id": id, "object": "text_completion", "created": 7, "model": "m", "choices": [],
            "usage": { "prompt_tokens": prompt, "completion_tokens": completion,
                       "total_tokens": prompt + completion },
        }))
        .unwrap()
    }

    fn texts(chunks: &[completions::Chunk]) -> Vec<(u32, String)> {
        chunks
            .iter()
            .flat_map(|chunk| chunk.choices.iter().map(|c| (c.index, c.text.clone())))
            .collect()
    }

    #[test]
    fn parts_reach_the_client_in_part_order_whatever_the_arrival_order() {
        let mut merge = FanOutStreamMerge::new(2, 1, 8, false);
        assert!(merge.push(1, chunk("b", 0, "second")).unwrap().is_empty());
        let first = merge.push(0, chunk("a", 0, "first")).unwrap();
        assert_eq!(texts(&first), [(0, "first".to_owned())]);
        assert!(merge.end(1).unwrap().is_empty(), "part 0 has not ended");
        let rest = merge.end(0).unwrap();
        assert_eq!(texts(&rest), [(1, "second".to_owned())]);
        assert!(merge.finish().is_none(), "no usage was asked for");
    }

    #[test]
    fn a_later_part_goes_straight_through_once_the_one_before_it_ended() {
        let mut merge = FanOutStreamMerge::new(2, 1, 8, false);
        assert!(merge.end(0).unwrap().is_empty());
        let live = merge.push(1, chunk("b", 0, "now")).unwrap();
        assert_eq!(texts(&live), [(1, "now".to_owned())]);
    }

    #[test]
    fn choices_are_numbered_across_the_parts_and_share_one_identity() {
        let mut merge = FanOutStreamMerge::new(2, 2, 8, false);
        let first = merge.push(0, chunk("a", 1, "x")).unwrap();
        merge.end(0).unwrap();
        let second = merge.push(1, chunk("b", 1, "y")).unwrap();
        assert_eq!(texts(&first), [(1, "x".to_owned())]);
        assert_eq!(
            texts(&second),
            [(3, "y".to_owned())],
            "part 1, choice 1, n = 2"
        );
        assert_eq!(second[0].id, "a", "one stream, one id");
    }

    #[test]
    fn usage_is_one_summed_chunk_and_only_for_a_client_that_asked() {
        let mut merge = FanOutStreamMerge::new(2, 1, 8, true);
        merge.push(0, chunk("a", 0, "x")).unwrap();
        assert!(merge.push(0, usage("a", 3, 4)).unwrap().is_empty());
        merge.end(0).unwrap();
        assert!(merge.push(1, usage("b", 10, 20)).unwrap().is_empty());
        merge.end(1).unwrap();
        let closing = merge.finish().expect("a usage chunk");
        let total = closing.usage.as_ref().unwrap();
        assert_eq!(
            (
                total.prompt_tokens,
                total.completion_tokens,
                total.total_tokens
            ),
            (Some(13), Some(24), Some(37))
        );
        assert!(closing.choices.is_empty());
    }

    #[test]
    fn a_part_without_usage_leaves_the_total_out_rather_than_report_a_partial_sum() {
        let mut merge = FanOutStreamMerge::new(2, 1, 8, true);
        merge.push(0, usage("a", 3, 4)).unwrap();
        merge.end(0).unwrap();
        merge.push(1, chunk("b", 0, "no usage")).unwrap();
        merge.end(1).unwrap();
        assert!(merge.finish().is_none());
    }

    #[test]
    fn a_part_that_runs_ahead_past_the_bound_ends_the_merge() {
        let mut merge = FanOutStreamMerge::new(2, 1, 1, false);
        merge.push(1, chunk("b", 0, "1")).unwrap();
        assert_eq!(
            merge.push(1, chunk("b", 0, "2")).unwrap_err(),
            FanOutStreamError::BufferExceeded { part: 1 }
        );
        assert_eq!(
            merge.push(5, chunk("c", 0, "?")).unwrap_err(),
            FanOutStreamError::UnknownPart { part: 5 }
        );
        let _: Value = json!(null);
    }
}
