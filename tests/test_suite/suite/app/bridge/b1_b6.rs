//! Request direction of B1–B6, one or more cases per row of each §7.5.3 lossy-field table.

use std::collections::BTreeMap;

use litellm_app::bridge::{
    BridgeError, Effort, EffortBudgets, EffortTable, Fidelity, LossyReport, ModelCaps, b1, b2, b3,
    b4, b5, b6,
};
use litellm_domain::router::policy::UnsupportedPolicy::{Drop, Reject};
use litellm_protocol::{chat, messages, responses};
use serde_json::{Value, json};

use super::{MODEL, cx, has, json as to_json, parse, unsupported};

fn chat_req(extra: Value) -> chat::Request {
    let mut body = json!({"model": "group", "messages": [{"role": "user", "content": "hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    parse(body)
}

fn messages_req(extra: Value) -> messages::Request {
    let mut body = json!({"model": "group", "max_tokens": 256, "messages": [{"role": "user", "content": "hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    parse(body)
}

fn responses_req(extra: Value) -> responses::Request {
    let mut body = json!({"model": "group", "input": "hi"});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    parse(body)
}

fn b1_ok(src: Value, caps: ModelCaps) -> (Value, LossyReport) {
    let table = EffortTable::default();
    let (out, report) = b1::request(&chat_req(src), &cx(&table, caps, Reject)).unwrap();
    (to_json(&out), report)
}

fn b2_ok(src: Value, caps: ModelCaps) -> (Value, LossyReport) {
    let table = EffortTable::default();
    let (out, report) = b2::request(&chat_req(src), &cx(&table, caps, Reject)).unwrap();
    (to_json(&out), report)
}

fn b3_ok(src: Value, caps: ModelCaps) -> (Value, LossyReport) {
    let table = EffortTable::default();
    let (out, report) = b3::request(&messages_req(src), &cx(&table, caps, Reject)).unwrap();
    (to_json(&out), report)
}

fn b4_ok(src: Value, caps: ModelCaps) -> (Value, LossyReport) {
    let table = EffortTable::default();
    let (out, report) = b4::request(&messages_req(src), &cx(&table, caps, Reject)).unwrap();
    (to_json(&out), report)
}

fn b5_ok(src: Value, caps: ModelCaps) -> (Value, LossyReport) {
    let table = EffortTable::default();
    let (out, report) = b5::request(&responses_req(src), &cx(&table, caps, Reject)).unwrap();
    (to_json(&out), report)
}

fn b6_ok(src: Value, caps: ModelCaps) -> (Value, LossyReport) {
    let table = EffortTable::default();
    let (out, report) = b6::request(&responses_req(src), &cx(&table, caps, Reject)).unwrap();
    (to_json(&out), report)
}

/// `reject` refuses `field` with its name; `drop` removes it and reports it as dropped.
fn assert_r5<T: serde::Serialize>(
    run: impl Fn(
        litellm_domain::router::policy::UnsupportedPolicy,
    ) -> Result<(T, LossyReport), BridgeError>,
    field: &str,
    absent_pointer: &str,
) {
    assert_eq!(
        run(Reject).err(),
        Some(unsupported(field)),
        "reject {field}"
    );
    let (out, report) = run(Drop).unwrap();
    assert!(
        has(&report, field, Fidelity::Unsupported),
        "drop {field}: {report:?}"
    );
    assert_eq!(report.dropped().collect::<Vec<_>>(), vec![field]);
    assert!(!report.lossless());
    assert_eq!(
        to_json(&out).pointer(absent_pointer),
        None,
        "{field} left in target"
    );
}

fn b1_r5(src: Value, field: &str, absent: &str) {
    let table = EffortTable::default();
    assert_r5(
        |policy| {
            b1::request(
                &chat_req(src.clone()),
                &cx(&table, ModelCaps::default(), policy),
            )
        },
        field,
        absent,
    );
}

fn b2_r5(src: Value, field: &str, absent: &str) {
    let table = EffortTable::default();
    assert_r5(
        |policy| {
            b2::request(
                &chat_req(src.clone()),
                &cx(&table, ModelCaps::default(), policy),
            )
        },
        field,
        absent,
    );
}

fn b3_r5(src: Value, field: &str, absent: &str) {
    let table = EffortTable::default();
    assert_r5(
        |policy| {
            b3::request(
                &messages_req(src.clone()),
                &cx(&table, ModelCaps::default(), policy),
            )
        },
        field,
        absent,
    );
}

fn b4_r5(src: Value, field: &str, absent: &str) {
    let table = EffortTable::default();
    assert_r5(
        |policy| {
            b4::request(
                &messages_req(src.clone()),
                &cx(&table, ModelCaps::default(), policy),
            )
        },
        field,
        absent,
    );
}

fn b5_r5(src: Value, field: &str, absent: &str) {
    let table = EffortTable::default();
    assert_r5(
        |policy| {
            b5::request(
                &responses_req(src.clone()),
                &cx(&table, ModelCaps::default(), policy),
            )
        },
        field,
        absent,
    );
}

fn b6_r5(src: Value, field: &str, absent: &str) {
    let table = EffortTable::default();
    assert_r5(
        |policy| {
            b6::request(
                &responses_req(src.clone()),
                &cx(&table, ModelCaps::default(), policy),
            )
        },
        field,
        absent,
    );
}

fn caps(set: impl FnOnce(&mut ModelCaps)) -> ModelCaps {
    let mut caps = ModelCaps::default();
    set(&mut caps);
    caps
}

// ---------------------------------------------------------------- effort table

#[test]
fn effort_table_converts_both_ways_per_model() {
    let table = EffortTable::default();
    assert_eq!(table.effort_to_budget(MODEL, Effort::Low), 1024);
    assert_eq!(table.effort_to_budget(MODEL, Effort::Medium), 2048);
    assert_eq!(table.effort_to_budget(MODEL, Effort::High), 4096);
    assert_eq!(table.effort_to_budget(MODEL, Effort::Xhigh), 8192);
    assert_eq!(table.budget_to_effort(MODEL, 500), Effort::Minimal);
    assert_eq!(table.budget_to_effort(MODEL, 1024), Effort::Low);
    assert_eq!(table.budget_to_effort(MODEL, 3000), Effort::Medium);
    assert_eq!(table.budget_to_effort(MODEL, 4096), Effort::High);
    assert_eq!(table.budget_to_effort(MODEL, 100_000), Effort::Xhigh);
    let own = EffortBudgets::new([10, 20, 30, 40, 50]).unwrap();
    let table = EffortTable::new(
        EffortBudgets::default(),
        BTreeMap::from([(MODEL.to_owned(), own)]),
    );
    assert_eq!(table.effort_to_budget(MODEL, Effort::Medium), 30);
    assert_eq!(table.budget_to_effort(MODEL, 45), Effort::High);
    assert_eq!(table.effort_to_budget("other", Effort::Medium), 2048);
    assert!(EffortBudgets::new([10, 30, 20, 40, 50]).is_err());
    assert!(EffortBudgets::new([0, 20, 30, 40, 50]).is_err());
}

// ---------------------------------------------------------------- B1 chat -> messages

#[test]
fn b1_multiple_system_messages_merge_into_system_blocks() {
    let (out, report) = b1_ok(
        json!({"messages": [
            {"role": "system", "content": "A"},
            {"role": "developer", "content": [{"type": "text", "text": "B"}]},
            {"role": "user", "content": "hi"}
        ]}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["system"],
        json!([{"type": "text", "text": "A"}, {"type": "text", "text": "B"}])
    );
    assert_eq!(out["messages"], json!([{"role": "user", "content": "hi"}]));
    assert!(has(&report, "messages.system", Fidelity::Mapped));
    assert!(report.lossless());
}

#[test]
fn b1_mid_conversation_system_degrades_to_marked_user_text() {
    let src = json!({"messages": [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "go"}
    ]});
    let (out, report) = b1_ok(src.clone(), ModelCaps::default());
    assert_eq!(out.get("system"), None);
    assert_eq!(
        out["messages"][1],
        json!({"role": "user", "content": [
            {"type": "text", "text": "Operator note (not from the user): the following was originally a mid-conversation system-role reminder."},
            {"type": "text", "text": "be brief"}
        ]})
    );
    assert!(has(&report, "messages.system", Fidelity::Lossy));
    assert_eq!(report.lossy().collect::<Vec<_>>(), vec!["messages.system"]);

    // A system turn after a user turn joins that user run: never `[user, system, user]`.
    let (out, report) = b1_ok(src, caps(|c| c.mid_conversation_system = true));
    assert_eq!(
        out["messages"],
        json!([
            {"role": "user", "content": "hi"},
            {"role": "user", "content": "go"},
            {"role": "system", "content": [{"type": "text", "text": "be brief"}]}
        ])
    );
    assert!(has(&report, "messages.system", Fidelity::Mapped));
    assert!(report.lossless());
}

const NOTE: &str = "Operator note (not from the user): the following was originally a mid-conversation system-role reminder.";

fn system_caps() -> ModelCaps {
    caps(|c| c.mid_conversation_system = true)
}

#[test]
fn b1_mid_conversation_system_after_assistant_moves_behind_next_user_run() {
    let (out, _) = b1_ok(
        json!({"messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
            {"role": "system", "content": "S"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"}
        ]}),
        system_caps(),
    );
    assert_eq!(
        out["messages"],
        json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [{"type": "text", "text": "a"}]},
            {"role": "user", "content": "q2"},
            {"role": "system", "content": [{"type": "text", "text": "S"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "a2"}]}
        ])
    );
}

#[test]
fn b1_mid_conversation_system_runs_on_one_user_run_merge() {
    let (out, _) = b1_ok(
        json!({"messages": [
            {"role": "user", "content": "q"},
            {"role": "system", "content": "A"},
            {"role": "user", "content": "q2"},
            {"role": "system", "content": "B"},
            {"role": "assistant", "content": "a"}
        ]}),
        system_caps(),
    );
    assert_eq!(
        out["messages"],
        json!([
            {"role": "user", "content": "q"},
            {"role": "user", "content": "q2"},
            {"role": "system", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "a"}]}
        ])
    );
}

#[test]
fn b1_mid_conversation_system_without_user_anchor_becomes_user_text() {
    let (out, report) = b1_ok(
        json!({"messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
            {"role": "system", "content": "S"}
        ]}),
        system_caps(),
    );
    assert_eq!(
        out["messages"][2],
        json!({"role": "user", "content": [{"type": "text", "text": NOTE}, {"type": "text", "text": "S"}]})
    );
    assert!(has(&report, "messages.system", Fidelity::Lossy));
}

#[test]
fn b1_mid_conversation_system_never_splits_tool_use_from_tool_result() {
    let src = json!({"messages": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": null, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ]},
        {"role": "system", "content": "S"},
        {"role": "tool", "tool_call_id": "call_1", "content": "r"}
    ]});
    let assistant = json!({"role": "assistant", "content": [
        {"type": "tool_use", "id": "call_1", "name": "f", "input": {}}
    ]});
    let result = json!({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "call_1", "content": "r"}
    ]});
    let (out, _) = b1_ok(src.clone(), ModelCaps::default());
    assert_eq!(
        out["messages"],
        json!([
            {"role": "user", "content": "q"},
            assistant,
            result,
            {"role": "user", "content": [{"type": "text", "text": NOTE}, {"type": "text", "text": "S"}]}
        ])
    );
    let (out, _) = b1_ok(src, system_caps());
    assert_eq!(
        out["messages"],
        json!([
            {"role": "user", "content": "q"},
            assistant,
            result,
            {"role": "system", "content": [{"type": "text", "text": "S"}]}
        ])
    );
}

#[test]
fn b1_thinking_budget_stays_below_max_tokens() {
    let reasoning = caps(|c| c.reasoning = true);
    let (out, report) = b1_ok(
        json!({"reasoning_effort": "high", "max_tokens": 2000}),
        reasoning,
    );
    assert_eq!(
        out["thinking"],
        json!({"type": "enabled", "budget_tokens": 1999})
    );
    assert!(report.lossless());

    let (out, report) = b1_ok(
        json!({"reasoning_effort": "low", "max_tokens": 1024}),
        reasoning,
    );
    assert_eq!(out.get("thinking"), None);
    assert!(has(&report, "reasoning_effort", Fidelity::Lossy));
}

#[test]
fn b1_forced_tool_choice_drops_thinking() {
    let reasoning = caps(|c| c.reasoning = true);
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    let (out, report) = b1_ok(
        json!({"tools": tools, "tool_choice": "required", "reasoning_effort": "low"}),
        reasoning,
    );
    assert_eq!(out["tool_choice"], json!({"type": "any"}));
    assert_eq!(out.get("thinking"), None);
    assert!(has(&report, "reasoning_effort", Fidelity::Lossy));

    let (out, report) = b1_ok(
        json!({"reasoning_effort": "low",
               "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}}}),
        reasoning,
    );
    assert_eq!(
        out["tool_choice"],
        json!({"type": "tool", "name": "json_tool_call"})
    );
    assert_eq!(out.get("thinking"), None);
    assert!(has(&report, "reasoning_effort", Fidelity::Lossy));
}

#[test]
fn b1_thinking_dropped_when_tool_history_lost_its_thinking() {
    let (out, report) = b1_ok(
        json!({"reasoning_effort": "low", "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": null,
             "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "sig"}],
             "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "r"}
        ]}),
        caps(|c| c.reasoning = true),
    );
    assert_eq!(out.get("thinking"), None);
    assert!(has(&report, "thinking_blocks", Fidelity::Lossy));
    assert!(has(&report, "reasoning_effort", Fidelity::Lossy));
}

#[test]
fn b1_foreign_tool_ids_are_rewritten_consistently() {
    let (out, report) = b1_ok(
        json!({"messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "functions.get_weather:0", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
                {"id": "toolu_ok-1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "functions.get_weather:0", "content": "a"},
            {"role": "tool", "tool_call_id": "toolu_ok-1", "content": "b"}
        ]}),
        ModelCaps::default(),
    );
    // sha256("functions.get_weather:0") starts with 79ac1aaa (computed with `shasum -a 256`).
    let rewritten = "functions_get_weather_0_79ac1aaa";
    assert_eq!(out["messages"][1]["content"][0]["id"], json!(rewritten));
    assert_eq!(out["messages"][1]["content"][1]["id"], json!("toolu_ok-1"));
    assert_eq!(
        out["messages"][2]["content"][0]["tool_use_id"],
        json!(rewritten)
    );
    assert_eq!(
        out["messages"][2]["content"][1]["tool_use_id"],
        json!("toolu_ok-1")
    );
    assert!(has(&report, "tool_calls.id", Fidelity::Mapped));
}

#[test]
fn b1_file_id_only_within_provider_family() {
    let src = json!({"messages": [{"role": "user", "content": [{"type": "file", "file": {"file_id": "file-abc"}}]}]});
    let table = EffortTable::default();
    let file_caps = caps(|c| c.file_input = true);
    let mut same = cx(&table, file_caps, Reject);
    same.same_provider_family = true;
    let (out, _) = b1::request(&chat_req(src.clone()), &same).unwrap();
    assert_eq!(
        to_json(&out)["messages"][0]["content"],
        json!([{"type": "document", "source": {"type": "file", "file_id": "file-abc"}}])
    );
    assert_eq!(
        b1::request(&chat_req(src.clone()), &cx(&table, file_caps, Reject)).err(),
        Some(unsupported("file.file_id"))
    );
    let (out, report) = b1::request(&chat_req(src), &cx(&table, file_caps, Drop)).unwrap();
    assert_eq!(to_json(&out)["messages"][0]["content"], json!([]));
    assert!(has(&report, "file.file_id", Fidelity::Unsupported));
}

#[test]
fn b1_many_unknown_keys_drop_is_bounded() {
    let mut body = serde_json::Map::new();
    (0..50_000).for_each(|i| {
        body.insert(format!("k{i}"), json!(0));
    });
    body.insert("bad\r\nname".into(), json!(0));
    let table = EffortTable::default();
    let started = std::time::Instant::now();
    let (_, report) = b1::request(
        &chat_req(Value::Object(body)),
        &cx(&table, ModelCaps::default(), Drop),
    )
    .unwrap();
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
    assert!(report.fields.len() <= 65, "{}", report.fields.len());
    assert!(report.omitted > 0);
    assert!(has(&report, "extra.*", Fidelity::Unsupported));
    assert!(report.dropped().all(|name| {
        name.len() <= 64
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_-.*".contains(&b))
    }));
    assert!(!report.lossless());
}

#[test]
fn b1_reported_names_are_sanitized_and_prefixed() {
    let table = EffortTable::default();
    let bad = b1::request(
        &chat_req(json!({"bad\r\nname": 1})),
        &cx(&table, ModelCaps::default(), Reject),
    );
    assert_eq!(bad.err(), Some(unsupported("extra.invalid_name")));
    let long = "x".repeat(65);
    let (_, report) = b1::request(
        &chat_req(json!({ long: 1 })),
        &cx(&table, ModelCaps::default(), Drop),
    )
    .unwrap();
    assert_eq!(
        report.dropped().collect::<Vec<_>>(),
        vec!["extra.invalid_name"]
    );
    b1_r5(
        json!({"messages": [{"role": "user", "content": "hi", "frobnicate": 1}]}),
        "messages.frobnicate",
        "/frobnicate",
    );
}

#[test]
fn b1_max_tokens_defaults_to_catalog_output() {
    let (out, report) = b1_ok(json!({}), ModelCaps::default());
    assert_eq!(out["max_tokens"], json!(8192));
    assert!(has(&report, "max_tokens", Fidelity::Mapped));

    let (out, report) = b1_ok(json!({"max_completion_tokens": 100}), ModelCaps::default());
    assert_eq!(out["max_tokens"], json!(100));
    assert!(!has(&report, "max_tokens", Fidelity::Mapped));
    let (out, _) = b1_ok(json!({"max_tokens": 77}), ModelCaps::default());
    assert_eq!(out["max_tokens"], json!(77));

    let table = EffortTable::default();
    let mut no_catalog = cx(&table, ModelCaps::default(), Reject);
    no_catalog.catalog_max_output = None;
    assert_eq!(
        b1::request(&chat_req(json!({})), &no_catalog).err(),
        Some(BridgeError::OutputCapRequired)
    );
}

#[test]
fn n_gt_1_to_messages_is_400() {
    let table = EffortTable::default();
    for policy in [Reject, Drop] {
        let result = b1::request(
            &chat_req(json!({"n": 2})),
            &cx(&table, ModelCaps::default(), policy),
        );
        assert_eq!(
            result.err(),
            Some(BridgeError::NGreaterThanOne),
            "{policy:?}"
        );
    }
    assert!(
        b1::request(
            &chat_req(json!({"n": 1})),
            &cx(&table, ModelCaps::default(), Reject)
        )
        .is_ok()
    );
}

#[test]
fn b1_sampling_params_are_unsupported() {
    for (field, value) in [
        ("logprobs", json!(true)),
        ("top_logprobs", json!(3)),
        ("logit_bias", json!({"50256": -100})),
        ("seed", json!(7)),
        ("presence_penalty", json!(0.5)),
        ("frequency_penalty", json!(0.5)),
    ] {
        b1_r5(json!({ field: value }), field, &format!("/{field}"));
    }
}

#[test]
fn b1_response_format_json_schema() {
    let src = json!({"response_format": {"type": "json_schema", "json_schema": {
        "name": "answer", "description": "the answer", "schema": {"type": "object", "properties": {"x": {"type": "integer"}}}
    }}});
    let (out, report) = b1_ok(src.clone(), caps(|c| c.structured_output = true));
    assert_eq!(
        out["output_config"],
        json!({"format": {"type": "json_schema", "schema": {"type": "object", "properties": {"x": {"type": "integer"}}}}})
    );
    assert_eq!(out.get("tools"), None);
    assert!(has(&report, "response_format", Fidelity::Mapped));

    let (out, report) = b1_ok(src, ModelCaps::default());
    assert_eq!(out.get("output_config"), None);
    assert_eq!(
        out["tools"],
        json!([{"name": "json_tool_call", "description": "the answer",
                "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}}}}])
    );
    assert_eq!(
        out["tool_choice"],
        json!({"type": "tool", "name": "json_tool_call"})
    );
    assert!(has(&report, "response_format", Fidelity::Lossy));
}

#[test]
fn b1_tool_choice_required_and_none() {
    let tools =
        json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let (out, report) = b1_ok(
        json!({"tools": tools, "tool_choice": "required"}),
        ModelCaps::default(),
    );
    assert_eq!(out["tool_choice"], json!({"type": "any"}));
    assert_eq!(
        out["tools"],
        json!([{"name": "f", "input_schema": {"type": "object"}}])
    );
    assert!(has(&report, "tool_choice", Fidelity::Mapped));

    let (out, report) = b1_ok(
        json!({"tools": tools, "tool_choice": "none"}),
        ModelCaps::default(),
    );
    assert_eq!(out.get("tools"), None);
    assert_eq!(out.get("tool_choice"), None);
    assert!(has(&report, "tool_choice", Fidelity::Mapped));

    let named = json!({"type": "function", "function": {"name": "f"}});
    let (out, _) = b1_ok(
        json!({"tools": tools, "tool_choice": named}),
        ModelCaps::default(),
    );
    assert_eq!(out["tool_choice"], json!({"type": "tool", "name": "f"}));
}

#[test]
fn b1_parallel_tool_calls_false_disables_parallel_tool_use() {
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    let (out, report) = b1_ok(
        json!({"tools": tools, "parallel_tool_calls": false}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["tool_choice"],
        json!({"type": "auto", "disable_parallel_tool_use": true})
    );
    assert_eq!(
        out["tools"],
        json!([{"name": "f", "input_schema": {"type": "object", "properties": {}}}])
    );
    assert!(has(&report, "parallel_tool_calls", Fidelity::Mapped));

    let (out, _) = b1_ok(
        json!({"tools": tools, "tool_choice": "required", "parallel_tool_calls": false}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["tool_choice"],
        json!({"type": "any", "disable_parallel_tool_use": true})
    );
}

#[test]
fn b1_reasoning_effort_maps_to_thinking_budget() {
    let reasoning = caps(|c| c.reasoning = true);
    let (out, report) = b1_ok(json!({"reasoning_effort": "high"}), reasoning);
    assert_eq!(
        out["thinking"],
        json!({"type": "enabled", "budget_tokens": 4096})
    );
    assert!(has(&report, "reasoning_effort", Fidelity::Mapped));

    let own = EffortTable::new(
        EffortBudgets::default(),
        BTreeMap::from([(
            MODEL.to_owned(),
            EffortBudgets::new([1100, 1200, 3300, 4400, 5500]).unwrap(),
        )]),
    );
    let (out, _) = b1::request(
        &chat_req(json!({"reasoning_effort": "medium"})),
        &cx(&own, reasoning, Reject),
    )
    .unwrap();
    assert_eq!(
        to_json(&out)["thinking"],
        json!({"type": "enabled", "budget_tokens": 3300})
    );

    let (out, _) = b1_ok(json!({"reasoning_effort": "none"}), reasoning);
    assert_eq!(out.get("thinking"), None);
    b1_r5(
        json!({"reasoning_effort": "low"}),
        "reasoning_effort",
        "/thinking",
    );
}

#[test]
fn b1_stop_over_four_is_truncated() {
    let (out, report) = b1_ok(
        json!({"stop": ["a", "b", "c", "d", "e"]}),
        ModelCaps::default(),
    );
    assert_eq!(out["stop_sequences"], json!(["a", "b", "c", "d"]));
    assert!(has(&report, "stop", Fidelity::Lossy));

    let (out, report) = b1_ok(json!({"stop": "END"}), ModelCaps::default());
    assert_eq!(out["stop_sequences"], json!(["END"]));
    assert!(has(&report, "stop", Fidelity::Mapped));
    assert!(report.lossless());
}

#[test]
fn b1_user_maps_to_metadata_user_id() {
    let (out, report) = b1_ok(json!({"user": "u-1"}), ModelCaps::default());
    assert_eq!(out["metadata"], json!({"user_id": "u-1"}));
    assert!(has(&report, "user", Fidelity::Mapped));
}

#[test]
fn b1_image_url_sources() {
    let message = |url: &str| json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]});
    let (out, _) = b1_ok(message("data:image/png;base64,AAAA"), ModelCaps::default());
    assert_eq!(
        out["messages"][0]["content"],
        json!([{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}])
    );
    let (out, report) = b1_ok(
        message("https://example.com/a.png"),
        caps(|c| c.image_url_source = true),
    );
    assert_eq!(
        out["messages"][0]["content"],
        json!([{"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}])
    );
    assert!(has(&report, "image_url", Fidelity::Mapped));
    b1_r5(
        message("https://example.com/a.png"),
        "image_url",
        "/messages/0/content/0",
    );
}

#[test]
fn b1_audio_input_is_unsupported() {
    b1_r5(
        json!({"messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
        ]}]}),
        "input_audio",
        "/messages/0/content/0",
    );
    b1_r5(
        json!({"audio": {"voice": "alloy", "format": "wav"}}),
        "audio",
        "/audio",
    );
}

#[test]
fn b1_unknown_or_malformed_part_is_never_converted() {
    // E-T4-2: an unknown part type, and a known one that fails its shape, both land in `Other`.
    b1_r5(
        json!({"messages": [{"role": "user", "content": [{"type": "hologram", "data": "x"}]}]}),
        "content.hologram",
        "/messages/0/content/0",
    );
    b1_r5(
        json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": 7}]}]}),
        "content.image_url",
        "/messages/0/content/0",
    );
}

#[test]
fn b1_unknown_top_level_field_is_unsupported() {
    b1_r5(json!({"frobnicate": true}), "frobnicate", "/frobnicate");
}

#[test]
fn b1_tool_round_trip_history() {
    let (out, report) = b1_ok(
        json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "w", "arguments": "{\"c\":\"x\"}"}},
                {"id": "call_2", "type": "function", "function": {"name": "w", "arguments": ""}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            {"role": "tool", "tool_call_id": "call_2", "content": "rain"}
        ]}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["messages"],
        json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "call_1", "name": "w", "input": {"c": "x"}},
                {"type": "tool_use", "id": "call_2", "name": "w", "input": {}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"},
                {"type": "tool_result", "tool_use_id": "call_2", "content": "rain"}
            ]}
        ])
    );
    assert!(report.lossless());
}

#[test]
fn b1_thinking_signature_only_within_family() {
    let src = json!({"messages": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "sig"}]},
        {"role": "user", "content": "q2"}
    ]});
    let table = EffortTable::default();
    let mut same = cx(&table, ModelCaps::default(), Reject);
    same.same_provider_family = true;
    let (out, report) = b1::request(&chat_req(src.clone()), &same).unwrap();
    assert_eq!(
        to_json(&out)["messages"][1]["content"],
        json!([{"type": "thinking", "thinking": "t", "signature": "sig"}, {"type": "text", "text": "a"}])
    );
    assert!(has(&report, "thinking_blocks", Fidelity::Mapped));

    let (out, report) = b1_ok(src, ModelCaps::default());
    assert_eq!(
        out["messages"][1]["content"],
        json!([{"type": "text", "text": "a"}])
    );
    assert!(has(&report, "thinking_blocks", Fidelity::Lossy));
}

// ---------------------------------------------------------------- B2 chat -> responses

#[test]
fn b2_messages_become_input_items() {
    let (out, report) = b2_ok(
        json!({"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "low"}}
            ]},
            {"role": "assistant", "content": "ok", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "done"}
        ]}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["input"],
        json!([
            {"type": "message", "role": "system", "content": "sys"},
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": "https://example.com/a.png", "detail": "low"}
            ]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok", "annotations": []}]},
            {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "done"}
        ])
    );
    assert!(has(&report, "messages", Fidelity::Mapped));
    assert!(has(&report, "messages.tool", Fidelity::Mapped));
    assert!(report.lossless());
}

#[test]
fn b2_n_gt_1_is_400() {
    let table = EffortTable::default();
    for policy in [Reject, Drop] {
        let result = b2::request(
            &chat_req(json!({"n": 3})),
            &cx(&table, ModelCaps::default(), policy),
        );
        assert_eq!(result.err(), Some(BridgeError::NGreaterThanOne));
    }
}

#[test]
fn b2_unsupported_params() {
    for (field, value) in [
        ("logit_bias", json!({"1": 1})),
        ("presence_penalty", json!(1.0)),
        ("frequency_penalty", json!(1.0)),
        ("seed", json!(1)),
        ("stop", json!(["x"])),
    ] {
        b2_r5(json!({ field: value }), field, &format!("/{field}"));
    }
}

#[test]
fn b2_logprobs_follow_model_support() {
    let (out, report) = b2_ok(
        json!({"logprobs": true, "top_logprobs": 2}),
        caps(|c| c.logprobs = true),
    );
    assert_eq!(out["include"], json!(["message.output_text.logprobs"]));
    assert_eq!(out["top_logprobs"], json!(2));
    assert!(has(&report, "logprobs", Fidelity::Mapped));
    b2_r5(json!({"logprobs": true}), "logprobs", "/include");
}

#[test]
fn b2_response_format_becomes_text_format() {
    let (out, report) = b2_ok(
        json!({"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}, "strict": true}}}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["text"],
        json!({"format": {"type": "json_schema", "name": "a", "schema": {"type": "object"}, "strict": true}})
    );
    assert!(has(&report, "response_format", Fidelity::Mapped));
    let (out, _) = b2_ok(
        json!({"response_format": {"type": "json_object"}}),
        ModelCaps::default(),
    );
    assert_eq!(out["text"], json!({"format": {"type": "json_object"}}));
}

#[test]
fn b2_max_completion_tokens_reasoning_and_store() {
    let (out, report) = b2_ok(
        json!({"max_completion_tokens": 300, "reasoning_effort": "low", "store": true}),
        caps(|c| c.reasoning = true),
    );
    assert_eq!(out["max_output_tokens"], json!(300));
    assert_eq!(out["reasoning"], json!({"effort": "low"}));
    assert_eq!(out["store"], json!(false));
    assert!(has(&report, "max_completion_tokens", Fidelity::Mapped));
    assert!(has(&report, "reasoning_effort", Fidelity::Mapped));
    assert!(has(&report, "store", Fidelity::Mapped));
    let (out, _) = b2_ok(json!({}), ModelCaps::default());
    assert_eq!(out["store"], json!(false));
    assert_eq!(out.get("max_output_tokens"), None);
}

// ---------------------------------------------------------------- B3 messages -> chat

#[test]
fn b3_cache_control_preserved_or_stripped() {
    let src =
        json!({"system": [{"type": "text", "text": "S", "cache_control": {"type": "ephemeral"}}]});
    let (out, report) = b3_ok(src.clone(), caps(|c| c.cache_control = true));
    assert_eq!(
        out["messages"][0],
        json!({"role": "system", "content": [{"type": "text", "text": "S", "cache_control": {"type": "ephemeral"}}]})
    );
    assert!(has(&report, "cache_control", Fidelity::Mapped));

    let (out, report) = b3_ok(src, ModelCaps::default());
    assert_eq!(
        out["messages"][0],
        json!({"role": "system", "content": [{"type": "text", "text": "S"}]})
    );
    assert!(has(&report, "cache_control", Fidelity::Lossy));
}

#[test]
fn b3_thinking_maps_to_reasoning_effort() {
    let (out, report) = b3_ok(
        json!({"thinking": {"type": "enabled", "budget_tokens": 5000}}),
        caps(|c| c.reasoning = true),
    );
    assert_eq!(out["reasoning_effort"], json!("high"));
    assert!(has(&report, "thinking", Fidelity::Mapped));
    b3_r5(
        json!({"thinking": {"type": "enabled", "budget_tokens": 5000}}),
        "thinking",
        "/reasoning_effort",
    );
}

#[test]
fn b3_history_thinking_signature_stripped_across_families() {
    let src = json!({"messages": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "t", "signature": "sig"},
            {"type": "text", "text": "a"}
        ]}
    ]});
    let (out, report) = b3_ok(src.clone(), ModelCaps::default());
    assert_eq!(
        out["messages"][1],
        json!({"role": "assistant", "content": [{"type": "text", "text": "a"}]})
    );
    assert!(has(&report, "thinking", Fidelity::Lossy));
    assert!(!report.lossless());

    let table = EffortTable::default();
    let mut same = cx(&table, ModelCaps::default(), Reject);
    same.same_provider_family = true;
    let (out, report) = b3::request(&messages_req(src), &same).unwrap();
    assert_eq!(
        to_json(&out)["messages"][1],
        json!({"role": "assistant", "content": [{"type": "text", "text": "a"}],
               "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "sig"}]})
    );
    assert!(has(&report, "thinking", Fidelity::Mapped));
    assert!(report.lossless());
}

#[test]
fn b3_top_k_needs_spec_support() {
    let (out, report) = b3_ok(json!({"top_k": 5}), caps(|c| c.top_k = true));
    assert_eq!(out["top_k"], json!(5));
    assert!(has(&report, "top_k", Fidelity::Mapped));
    b3_r5(json!({"top_k": 5}), "top_k", "/top_k");
}

#[test]
fn b3_stop_sequences_map_to_stop() {
    let (out, report) = b3_ok(json!({"stop_sequences": ["x", "y"]}), ModelCaps::default());
    assert_eq!(out["stop"], json!(["x", "y"]));
    assert!(has(&report, "stop_sequences", Fidelity::Mapped));
}

#[test]
fn b3_pdf_document_needs_file_support() {
    let src = json!({"messages": [{"role": "user", "content": [
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}, "title": "r.pdf"}
    ]}]});
    let (out, report) = b3_ok(src.clone(), caps(|c| c.file_input = true));
    assert_eq!(
        out["messages"][0]["content"],
        json!([{"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBE", "filename": "r.pdf"}}])
    );
    assert!(has(&report, "document", Fidelity::Mapped));
    b3_r5(src, "document", "/messages/0");
}

#[test]
fn b3_search_result_and_citations_become_text() {
    let (out, report) = b3_ok(
        json!({"messages": [
            {"role": "user", "content": [{"type": "search_result", "source": "https://s.example", "title": "T",
                "content": [{"type": "text", "text": "body"}]}]},
            {"role": "assistant", "content": [{"type": "text", "text": "cited", "citations": [{"type": "char_location"}]}]}
        ]}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["messages"][0]["content"],
        json!([{"type": "text", "text": "T (https://s.example)\nbody"}])
    );
    assert_eq!(
        out["messages"][1]["content"],
        json!([{"type": "text", "text": "cited"}])
    );
    assert!(has(&report, "search_result", Fidelity::Lossy));
    assert!(has(&report, "citations", Fidelity::Lossy));
}

#[test]
fn b3_tool_result_image_splits_into_user_message() {
    let (out, report) = b3_ok(
        json!({"messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "shot", "input": {"x": 1}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                    {"type": "text", "text": "here"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
                ]},
                {"type": "text", "text": "next"}
            ]}
        ]}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["messages"],
        json!([
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "shot", "arguments": "{\"x\":1}"}}
            ]},
            {"role": "tool", "tool_call_id": "toolu_1", "content": [{"type": "text", "text": "here"}]},
            {"role": "user", "content": [{"type": "image_url", "image_url": "data:image/png;base64,AAAA"}]},
            {"role": "user", "content": [{"type": "text", "text": "next"}]}
        ])
    );
    assert!(has(&report, "tool_result.image", Fidelity::Lossy));
}

#[test]
fn b3_server_tools_mcp_and_container_are_unsupported() {
    let tools = json!([
        {"name": "f", "input_schema": {"type": "object"}},
        {"type": "web_search_20250305", "name": "web_search"}
    ]);
    b3_r5(json!({"tools": tools}), "web_search_20250305", "/tools/1");
    b3_r5(
        json!({"tools": [{"type": "code_execution_20250522", "name": "code_execution"}]}),
        "code_execution_20250522",
        "/tools/0",
    );
    b3_r5(
        json!({"tools": [{"type": "web_fetch_20250910", "name": "web_fetch"}]}),
        "web_fetch_20250910",
        "/tools/0",
    );
    b3_r5(
        json!({"mcp_servers": [{"type": "url", "url": "https://m.example", "name": "m"}]}),
        "mcp_servers",
        "/mcp_servers",
    );
    b3_r5(json!({"container": "c-1"}), "container", "/container");
}

#[test]
fn b3_metadata_user_id_maps_to_user() {
    let (out, report) = b3_ok(
        json!({"metadata": {"user_id": "u-9"}}),
        ModelCaps::default(),
    );
    assert_eq!(out["user"], json!("u-9"));
    assert!(has(&report, "metadata.user_id", Fidelity::Mapped));
}

#[test]
fn b3_tool_choice_and_parallel_use() {
    let (out, report) = b3_ok(
        json!({"tools": [{"name": "f", "input_schema": {"type": "object"}}],
               "tool_choice": {"type": "any", "disable_parallel_tool_use": true}}),
        ModelCaps::default(),
    );
    assert_eq!(out["tool_choice"], json!("required"));
    assert_eq!(out["parallel_tool_calls"], json!(false));
    assert_eq!(
        out["tools"],
        json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}])
    );
    assert!(has(&report, "disable_parallel_tool_use", Fidelity::Mapped));
}

#[test]
fn b3_stream_asks_for_usage() {
    let (out, _) = b3_ok(json!({"stream": true}), ModelCaps::default());
    assert_eq!(out["stream_options"], json!({"include_usage": true}));
    assert_eq!(out["max_tokens"], json!(256));
}

// ---------------------------------------------------------------- B4 messages -> responses

#[test]
fn b4_thinking_maps_to_reasoning_and_history_is_stripped() {
    let (out, report) = b4_ok(
        json!({"thinking": {"type": "enabled", "budget_tokens": 2048},
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "t", "signature": "s"}, {"type": "text", "text": "a"}]},
            {"role": "user", "content": "q2"}
        ]}),
        caps(|c| c.reasoning = true),
    );
    assert_eq!(out["reasoning"], json!({"effort": "medium"}));
    assert_eq!(
        out["input"],
        json!([
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "a", "annotations": []}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "q2"}]}
        ])
    );
    assert!(has(&report, "thinking", Fidelity::Mapped));
    assert!(has(&report, "thinking", Fidelity::Lossy));
    b4_r5(
        json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}),
        "thinking",
        "/reasoning",
    );
}

#[test]
fn b4_cache_control_is_lossy() {
    let (out, report) = b4_ok(
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}]}]}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["input"],
        json!([{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x"}]}])
    );
    assert!(has(&report, "cache_control", Fidelity::Lossy));
}

#[test]
fn b4_web_search_maps_and_other_server_tools_do_not() {
    let (out, report) = b4_ok(
        json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
        caps(|c| c.web_search = true),
    );
    assert_eq!(out["tools"], json!([{"type": "web_search"}]));
    assert!(has(&report, "tools.web_search", Fidelity::Mapped));
    b4_r5(
        json!({"tools": [{"type": "code_execution_20250522", "name": "code_execution"}]}),
        "code_execution_20250522",
        "/tools/0",
    );
    b4_r5(
        json!({"mcp_servers": [{"type": "url", "url": "https://m.example", "name": "m"}]}),
        "mcp_servers",
        "/mcp_servers",
    );
}

#[test]
fn b4_top_k_and_stop_sequences_are_unsupported() {
    b4_r5(json!({"top_k": 3}), "top_k", "/top_k");
    b4_r5(json!({"stop_sequences": ["x"]}), "stop_sequences", "/stop");
}

#[test]
fn b4_tool_use_id_becomes_call_id() {
    let (out, report) = b4_ok(
        json!({"messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_01A", "name": "f", "input": {"a": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01A", "content": "r"}]}
        ]}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["input"],
        json!([
            {"type": "function_call", "call_id": "toolu_01A", "name": "f", "arguments": "{\"a\":1}"},
            {"type": "function_call_output", "call_id": "toolu_01A", "output": "r"}
        ])
    );
    assert!(has(&report, "tool_use.id", Fidelity::Mapped));
    assert_eq!(out["max_output_tokens"], json!(256));
    assert_eq!(out["store"], json!(false));
}

// ---------------------------------------------------------------- B5 responses -> chat

#[test]
fn b5_instructions_become_first_system_message() {
    let (out, report) = b5_ok(json!({"instructions": "be terse"}), ModelCaps::default());
    assert_eq!(
        out["messages"],
        json!([{"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"}])
    );
    assert!(has(&report, "instructions", Fidelity::Mapped));
}

/// User ruling 2026-12-04 (Python parity): Responses `metadata` annotates the stored response
/// and is never part of the bridged chat body.
#[test]
fn b5_metadata_stays_out_of_the_chat_body() {
    let (out, _) = b5_ok(json!({"metadata": {"n": "a"}}), ModelCaps::default());
    assert!(out.get("metadata").is_none(), "{out}");
}

#[test]
fn b5_builtin_tools_are_unsupported() {
    for kind in [
        "web_search",
        "file_search",
        "code_interpreter",
        "computer_use_preview",
        "image_generation",
        "mcp",
    ] {
        b5_r5(
            json!({"tools": [{"type": kind}]}),
            &format!("tools.{kind}"),
            "/tools/0",
        );
    }
}

#[test]
fn b5_lossy_fields() {
    let (out, report) = b5_ok(
        json!({"reasoning": {"effort": "low", "summary": "auto"}, "include": ["reasoning.encrypted_content"],
               "text": {"verbosity": "low"}, "truncation": "auto"}),
        caps(|c| c.reasoning = true),
    );
    assert_eq!(out["reasoning_effort"], json!("low"));
    assert_eq!(out.get("verbosity"), None);
    for field in [
        "reasoning.summary",
        "include",
        "text.verbosity",
        "truncation",
    ] {
        assert!(has(&report, field, Fidelity::Lossy), "{field}");
    }
    let (out, report) = b5_ok(
        json!({"text": {"verbosity": "low"}}),
        caps(|c| c.verbosity = true),
    );
    assert_eq!(out["verbosity"], json!("low"));
    assert!(has(&report, "text.verbosity", Fidelity::Mapped));
}

#[test]
fn b5_background_is_transparent_and_conversation_unexpanded_is_refused() {
    let (out, report) = b5_ok(json!({"background": true}), ModelCaps::default());
    assert_eq!(out.get("background"), None);
    assert!(has(&report, "background", Fidelity::Mapped));
    b5_r5(
        json!({"conversation": "conv_1"}),
        "conversation",
        "/conversation",
    );
}

#[test]
fn b5_reasoning_items_are_stripped() {
    let (out, report) = b5_ok(
        json!({"input": [
            {"role": "user", "content": "q"},
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAA"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "out"}
        ]}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["messages"],
        json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]},
            {"role": "tool", "content": "out", "tool_call_id": "c1"}
        ])
    );
    assert!(has(&report, "reasoning", Fidelity::Lossy));
}

#[test]
fn b5_max_output_tokens_and_format() {
    let (out, report) = b5_ok(
        json!({"max_output_tokens": 128, "text": {"format": {"type": "json_schema", "name": "a", "schema": {"type": "object"}}}}),
        ModelCaps::default(),
    );
    assert_eq!(out["max_completion_tokens"], json!(128));
    assert_eq!(
        out["response_format"],
        json!({"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}})
    );
    assert!(has(&report, "max_output_tokens", Fidelity::Mapped));
    assert!(has(&report, "text.format", Fidelity::Mapped));
}

// ---------------------------------------------------------------- B6 responses -> messages

#[test]
fn b6_instructions_become_system() {
    let (out, report) = b6_ok(
        json!({"instructions": "I", "input": [{"role": "developer", "content": "D"}, {"role": "user", "content": "u"}]}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["system"],
        json!([{"type": "text", "text": "I"}, {"type": "text", "text": "D"}])
    );
    assert_eq!(out["messages"], json!([{"role": "user", "content": "u"}]));
    assert!(has(&report, "instructions", Fidelity::Mapped));
}

#[test]
fn b6_reasoning_effort_maps_to_thinking_budget() {
    let (out, report) = b6_ok(
        json!({"reasoning": {"effort": "low"}}),
        caps(|c| c.reasoning = true),
    );
    assert_eq!(
        out["thinking"],
        json!({"type": "enabled", "budget_tokens": 1024})
    );
    assert!(has(&report, "reasoning.effort", Fidelity::Mapped));
    b6_r5(
        json!({"reasoning": {"effort": "low"}}),
        "reasoning.effort",
        "/thinking",
    );
}

#[test]
fn b6_web_search_maps_when_model_supports_it() {
    let (out, report) = b6_ok(
        json!({"tools": [{"type": "web_search"}]}),
        caps(|c| c.web_search = true),
    );
    assert_eq!(
        out["tools"],
        json!([{"type": "web_search_20250305", "name": "web_search"}])
    );
    assert!(has(&report, "tools.web_search", Fidelity::Mapped));
    b6_r5(
        json!({"tools": [{"type": "web_search"}]}),
        "tools.web_search",
        "/tools",
    );
}

#[test]
fn b6_other_builtin_tools_are_unsupported() {
    for kind in [
        "file_search",
        "code_interpreter",
        "computer_use_preview",
        "image_generation",
        "mcp",
    ] {
        b6_r5(
            json!({"tools": [{"type": kind}]}),
            &format!("tools.{kind}"),
            "/tools",
        );
    }
}

#[test]
fn b6_max_output_tokens_maps_or_defaults_to_catalog() {
    let (out, report) = b6_ok(json!({"max_output_tokens": 64}), ModelCaps::default());
    assert_eq!(out["max_tokens"], json!(64));
    assert!(has(&report, "max_output_tokens", Fidelity::Mapped));
    let (out, report) = b6_ok(json!({}), ModelCaps::default());
    assert_eq!(out["max_tokens"], json!(8192));
    assert!(has(&report, "max_tokens", Fidelity::Mapped));
}

#[test]
fn b6_json_schema_native_or_forced_tool() {
    let src = json!({"text": {"format": {"type": "json_schema", "name": "a", "schema": {"type": "object"}}}});
    let (out, report) = b6_ok(src.clone(), caps(|c| c.structured_output = true));
    assert_eq!(
        out["output_config"],
        json!({"format": {"type": "json_schema", "schema": {"type": "object"}}})
    );
    assert!(has(&report, "text.format", Fidelity::Mapped));
    let (out, report) = b6_ok(src, ModelCaps::default());
    assert_eq!(
        out["tools"],
        json!([{"name": "json_tool_call", "input_schema": {"type": "object"}}])
    );
    assert_eq!(
        out["tool_choice"],
        json!({"type": "tool", "name": "json_tool_call"})
    );
    assert!(has(&report, "text.format", Fidelity::Lossy));
}

#[test]
fn b6_encrypted_reasoning_is_stripped() {
    let (out, report) = b6_ok(
        json!({"input": [
            {"role": "user", "content": [{"type": "input_text", "text": "q"}]},
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAA"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "a", "annotations": []}]},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{\"k\":2}"},
            {"type": "function_call_output", "call_id": "c1", "output": "r"}
        ]}),
        ModelCaps::default(),
    );
    assert_eq!(
        out["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "a"},
                {"type": "tool_use", "id": "c1", "name": "f", "input": {"k": 2}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "r"}]}
        ])
    );
    assert!(has(&report, "reasoning", Fidelity::Lossy));
    assert!(!report.lossless());
}

// ---------------------------------------------------------------- fix round 1 (E-T12-1)

#[test]
fn b2_b5_reasoning_needs_a_reasoning_model() {
    b2_r5(
        json!({"reasoning_effort": "low"}),
        "reasoning_effort",
        "/reasoning",
    );
    b5_r5(
        json!({"reasoning": {"effort": "low"}}),
        "reasoning.effort",
        "/reasoning_effort",
    );
    let (out, report) = b2_ok(json!({"reasoning_effort": "none"}), ModelCaps::default());
    assert_eq!(out.get("reasoning"), None);
    assert!(has(&report, "reasoning_effort", Fidelity::Mapped));
}

#[test]
fn b4_web_search_needs_support_and_maps_domains_and_location() {
    let location = json!({"type": "approximate", "city": "Paris", "country": "FR"});
    let (out, report) = b4_ok(
        json!({"tools": [{"type": "web_search_20250305", "name": "web_search",
                          "allowed_domains": ["example.com"], "user_location": location}]}),
        caps(|c| c.web_search = true),
    );
    assert_eq!(
        out["tools"],
        json!([{"type": "web_search", "filters": {"allowed_domains": ["example.com"]},
                "user_location": {"type": "approximate", "city": "Paris", "country": "FR"}}])
    );
    assert!(has(&report, "tools.web_search", Fidelity::Mapped));
    b4_r5(
        json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
        "web_search_20250305",
        "/tools/0",
    );
    let table = EffortTable::default();
    let src = messages_req(
        json!({"tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}]}),
    );
    assert_eq!(
        b4::request(&src, &cx(&table, caps(|c| c.web_search = true), Reject)).err(),
        Some(unsupported("tools.web_search.max_uses"))
    );
}

#[test]
fn b3_b4_file_ids_only_within_provider_family() {
    let src = json!({"messages": [{"role": "user", "content": [
        {"type": "document", "source": {"type": "file", "file_id": "file_011"}}
    ]}]});
    b3_r5(src.clone(), "document.file_id", "/messages/0");
    b4_r5(src.clone(), "document.file_id", "/input/0");
    let table = EffortTable::default();
    let mut same = cx(&table, caps(|c| c.file_input = true), Reject);
    same.same_provider_family = true;
    let (out, _) = b4::request(&messages_req(src), &same).unwrap();
    assert_eq!(
        to_json(&out)["input"],
        json!([{"type": "message", "role": "user", "content": [{"type": "input_file", "file_id": "file_011"}]}])
    );
}

#[test]
fn b5_b6_file_ids_only_within_provider_family() {
    let src = json!({"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "file-9"}]}]});
    b5_r5(src.clone(), "input_file.file_id", "/messages/0/content/0");
    let table = EffortTable::default();
    let file_caps = caps(|c| c.file_input = true);
    assert_eq!(
        b6::request(&responses_req(src.clone()), &cx(&table, file_caps, Reject)).err(),
        Some(unsupported("input_file.file_id"))
    );
    let mut same = cx(&table, file_caps, Reject);
    same.same_provider_family = true;
    let (out, _) = b6::request(&responses_req(src), &same).unwrap();
    assert_eq!(
        to_json(&out)["messages"][0]["content"],
        json!([{"type": "document", "source": {"type": "file", "file_id": "file-9"}}])
    );
}

#[test]
fn b6_tool_history_without_thinking_drops_thinking_and_rewrites_ids() {
    let (out, report) = b6_ok(
        json!({"reasoning": {"effort": "low"}, "input": [
            {"role": "user", "content": "q"},
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAA"},
            {"type": "function_call", "call_id": "functions.get_weather:0", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "functions.get_weather:0", "output": "r"}
        ]}),
        caps(|c| c.reasoning = true),
    );
    assert_eq!(out.get("thinking"), None);
    assert!(has(&report, "reasoning.effort", Fidelity::Lossy));
    // sha256("functions.get_weather:0") starts with 79ac1aaa (computed with `shasum -a 256`).
    assert_eq!(
        out["messages"][1]["content"][0]["id"],
        json!("functions_get_weather_0_79ac1aaa")
    );
    assert_eq!(
        out["messages"][2]["content"][0]["tool_use_id"],
        json!("functions_get_weather_0_79ac1aaa")
    );
}

#[test]
fn b6_thinking_budget_stays_below_max_tokens() {
    let (out, _) = b6_ok(
        json!({"reasoning": {"effort": "high"}, "max_output_tokens": 3000}),
        caps(|c| c.reasoning = true),
    );
    assert_eq!(
        out["thinking"],
        json!({"type": "enabled", "budget_tokens": 2999})
    );
}

// ---------------------------------------------------------------- fix round 2 (E-T12-1 ③)

// sha256("a.b") = 2e7336dc8eba87ef472df568c35482abf2575dc3e5eac0c5c62b8ffaeac2c934 (`shasum -a 256`).
const A_B_SHORT: &str = "a_b_2e7336dc";
const A_B_FULL: &str = "a_b_2e7336dc8eba87ef472df568c35482abf2575dc3e5eac0c5c62b8ffaeac2c934";

fn tool_history(ids: &[&str]) -> Value {
    let calls: Vec<Value> = ids
        .iter()
        .map(|id| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}}))
        .collect();
    let results = ids
        .iter()
        .map(|id| json!({"role": "tool", "tool_call_id": id, "content": format!("for {id}")}));
    let messages: Vec<Value> = [
        json!({"role": "user", "content": "q"}),
        json!({"role": "assistant", "content": null, "tool_calls": calls}),
    ]
    .into_iter()
    .chain(results)
    .collect();
    json!({ "messages": messages })
}

#[test]
fn b1_rewritten_tool_id_never_takes_a_kept_id() {
    let (out, _) = b1_ok(tool_history(&["a.b", A_B_SHORT]), ModelCaps::default());
    assert_eq!(out["messages"][1]["content"][0]["id"], json!(A_B_FULL));
    assert_eq!(out["messages"][1]["content"][1]["id"], json!(A_B_SHORT));
    assert_eq!(
        out["messages"][2]["content"],
        json!([
            {"type": "tool_result", "tool_use_id": A_B_FULL, "content": "for a.b"},
            {"type": "tool_result", "tool_use_id": A_B_SHORT, "content": format!("for {A_B_SHORT}")}
        ])
    );
}

#[test]
fn b1_b6_tool_id_with_no_free_rewrite_is_malformed() {
    let table = EffortTable::default();
    let src = chat_req(tool_history(&["a.b", A_B_SHORT, A_B_FULL]));
    assert_eq!(
        b1::request(&src, &cx(&table, ModelCaps::default(), Drop)).err(),
        Some(BridgeError::Malformed {
            field: "tool_calls.id".to_owned()
        })
    );
    let input: Vec<Value> = ["a.b", A_B_SHORT, A_B_FULL]
        .into_iter()
        .map(|id| json!({"type": "function_call", "call_id": id, "name": "f", "arguments": "{}"}))
        .collect();
    let src = responses_req(json!({ "input": input }));
    assert_eq!(
        b6::request(&src, &cx(&table, ModelCaps::default(), Drop)).err(),
        Some(BridgeError::Malformed {
            field: "tool_calls.id".to_owned()
        })
    );
}

#[test]
fn b1_thinking_drops_temperature_other_than_one() {
    let reasoning = caps(|c| c.reasoning = true);
    let (out, report) = b1_ok(
        json!({"reasoning_effort": "low", "max_tokens": 4000, "temperature": 0.7}),
        reasoning,
    );
    assert!(out.get("thinking").is_some());
    assert_eq!(out.get("temperature"), None);
    assert!(has(&report, "temperature", Fidelity::Lossy));

    let (out, report) = b1_ok(
        json!({"reasoning_effort": "low", "max_tokens": 4000, "temperature": 1.0}),
        reasoning,
    );
    assert_eq!(out["temperature"], json!(1.0));
    assert!(!has(&report, "temperature", Fidelity::Lossy));

    let (out, _) = b1_ok(
        json!({"reasoning_effort": "low", "max_tokens": 1024, "temperature": 0.7}),
        reasoning,
    );
    assert_eq!(out.get("thinking"), None);
    assert_eq!(
        out["temperature"],
        json!(0.7),
        "no thinking, no restriction"
    );
}

#[test]
fn b6_thinking_drops_temperature_other_than_one() {
    let (out, report) = b6_ok(
        json!({"reasoning": {"effort": "low"}, "max_output_tokens": 4000, "temperature": 0.2}),
        caps(|c| c.reasoning = true),
    );
    assert!(out.get("thinking").is_some());
    assert_eq!(out.get("temperature"), None);
    assert!(has(&report, "temperature", Fidelity::Lossy));
}

fn malformed_messages() -> Option<BridgeError> {
    Some(BridgeError::Malformed {
        field: "messages".to_owned(),
    })
}

#[test]
fn b1_b6_nothing_but_system_leaves_no_messages_to_send() {
    let table = EffortTable::default();
    let src = chat_req(json!({"messages": [{"role": "system", "content": "rules"}]}));
    assert_eq!(
        b1::request(&src, &cx(&table, ModelCaps::default(), Reject)).err(),
        malformed_messages()
    );
    let src = responses_req(json!({"instructions": "rules", "input": []}));
    assert_eq!(
        b6::request(&src, &cx(&table, ModelCaps::default(), Reject)).err(),
        malformed_messages()
    );
}

#[test]
fn b1_empty_assistant_text_is_reported_lossy() {
    let (out, report) = b1_ok(
        json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "again"}
        ]}),
        ModelCaps::default(),
    );
    assert_eq!(out["messages"].as_array().map(Vec::len), Some(2));
    assert!(has(&report, "messages.content", Fidelity::Lossy));
}

#[test]
fn b1_b6_thinking_keeps_top_p_only_inside_the_allowed_band() {
    let reasoning = caps(|c| c.reasoning = true);
    for (top_p, kept) in [(0.5, false), (0.97, true), (0.95, true), (1.0, true)] {
        let (out, report) = b1_ok(
            json!({"reasoning_effort": "low", "max_tokens": 4000, "top_p": top_p}),
            reasoning,
        );
        assert!(out.get("thinking").is_some());
        assert_eq!(out.get("top_p").is_some(), kept, "b1 top_p {top_p}");
        assert_eq!(has(&report, "top_p", Fidelity::Lossy), !kept);
        let (out, report) = b6_ok(
            json!({"reasoning": {"effort": "low"}, "max_output_tokens": 4000, "top_p": top_p}),
            reasoning,
        );
        assert!(out.get("thinking").is_some());
        assert_eq!(out.get("top_p").is_some(), kept, "b6 top_p {top_p}");
        assert_eq!(has(&report, "top_p", Fidelity::Lossy), !kept);
    }
    let (out, report) = b1_ok(json!({"top_p": 0.5}), reasoning);
    assert_eq!(out["top_p"], json!(0.5));
    assert!(report.lossless());
}

#[test]
fn b1_empty_assistant_text_is_lossy_only_when_nothing_else_remains() {
    let history = |assistant: Value| {
        json!({"messages": [
            {"role": "user", "content": "hi"},
            assistant,
            {"role": "tool", "tool_call_id": "call_1", "content": "r"}
        ]})
    };
    let call =
        json!([{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]);
    let (_, report) = b1_ok(
        history(json!({"role": "assistant", "content": "", "tool_calls": call})),
        ModelCaps::default(),
    );
    assert!(!has(&report, "messages.content", Fidelity::Lossy));
    let (_, report) = b1_ok(
        history(json!({"role": "assistant", "content": ""})),
        ModelCaps::default(),
    );
    assert!(has(&report, "messages.content", Fidelity::Lossy));
}
