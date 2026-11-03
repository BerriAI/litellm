//! Request direction of B7–B10, one or more cases per row of each §7.5.3 lossy-field table.
//! Response rows (B7 `choices[].text`, B8 `thoughtSignature`/`usageMetadata`, B9 outputs) belong
//! to the response direction (Task 40).

use litellm_app::bridge::{
    BridgeError, EffortTable, Fidelity, LossyReport, ModelCaps, b7, b8, b9, b10,
};
use litellm_domain::router::policy::UnsupportedPolicy::{self, Drop, Reject};
use litellm_protocol::{a2a, completions, generate_content as gc, interactions};
use serde::Serialize;
use serde_json::{Value, json};

use super::{MODEL, cx, has, json as to_json, parse, unsupported};

fn caps() -> ModelCaps {
    ModelCaps::default()
}

/// `reject` refuses `field` with its name; `drop` removes it and reports it as dropped.
fn assert_r5<T: Serialize>(
    run: impl Fn(UnsupportedPolicy) -> Result<(T, LossyReport), BridgeError>,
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

fn tc(extra: Value) -> completions::Request {
    let mut body = json!({"model": "group", "prompt": "hi"});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    parse(body)
}

fn gcr(body: Value) -> gc::Request {
    parse(body)
}

fn inter(extra: Value) -> interactions::Request {
    let mut body = json!({"model": "gemini-x", "input": "hi"});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    parse(body)
}

fn a2a_msg(parts: Value) -> a2a::MessageSendParams {
    parse(
        json!({"message": {"kind": "message", "role": "user", "messageId": "m1", "parts": parts}}),
    )
}

// ---- B7 -------------------------------------------------------------------------------------

#[test]
fn b7_string_prompt_is_one_user_turn_on_every_target() {
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    let (chat, report) = b7::to_chat(&tc(json!({})), &cx).unwrap();
    assert_eq!(
        to_json(&chat)["messages"],
        json!([{"role": "user", "content": "hi"}])
    );
    assert!(has(&report, "prompt", Fidelity::Mapped));
    let (msgs, _) = b7::to_messages(&tc(json!({})), &cx).unwrap();
    assert_eq!(
        to_json(&msgs)["messages"],
        json!([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    );
    let (resp, _) = b7::to_responses(&tc(json!({})), &cx).unwrap();
    assert_eq!(
        to_json(&resp)["input"],
        json!([{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}])
    );
    assert_eq!(to_json(&resp)["store"], json!(false));
}

#[test]
fn b7_string_array_fans_out_in_order() {
    let prompts = vec!["first".to_owned(), "second".to_owned(), "third".to_owned()];
    let parts = b7::fan_out(&prompts);
    assert_eq!(
        parts
            .iter()
            .map(|p| (p.part_index, p.prompt.as_str()))
            .collect::<Vec<_>>(),
        vec![(0, "first"), (1, "second"), (2, "third")]
    );
    let src = tc(json!({"prompt": prompts, "max_tokens": 7, "temperature": 0.5}));
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    for part in &parts {
        let (chat, _) = b7::to_chat(&part.request(&src), &cx).unwrap();
        let chat = to_json(&chat);
        assert_eq!(
            chat["messages"],
            json!([{"role": "user", "content": part.prompt}])
        );
        assert_eq!(chat["max_completion_tokens"], json!(7));
        assert_eq!(chat["temperature"], json!(0.5));
    }
    assert_eq!(
        b7::to_chat(&src, &cx).err(),
        Some(BridgeError::Malformed {
            field: "prompt".to_owned()
        }),
        "an unsplit batch never reaches an upstream"
    );
}

#[test]
fn b7_token_array_unsupported() {
    let table = EffortTable::default();
    for prompt in [json!([1, 2, 3]), json!([[1, 2], [3]])] {
        for policy in [Reject, Drop] {
            let cx = cx(&table, caps(), policy);
            assert_eq!(
                b7::to_chat(&tc(json!({"prompt": prompt})), &cx).err(),
                Some(unsupported("prompt")),
                "a token prompt is refused under {policy:?}"
            );
        }
    }
}

#[test]
fn b7_fim_echo_best_of_logprobs_follow_r5() {
    let table = EffortTable::default();
    for (field, value) in [
        ("suffix", json!("tail")),
        ("echo", json!(true)),
        ("best_of", json!(3)),
        ("logprobs", json!(2)),
    ] {
        let src = tc(obj(field, value));
        assert_r5(
            |p| b7::to_chat(&src, &cx(&table, caps(), p)),
            field,
            &format!("/{field}"),
        );
    }
}

#[test]
fn b7_n_gt_1_only_to_chat() {
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Drop);
    let src = tc(json!({"n": 3}));
    let (chat, _) = b7::to_chat(&src, &cx).unwrap();
    assert_eq!(to_json(&chat)["n"], json!(3));
    assert_eq!(
        b7::to_messages(&src, &cx).err(),
        Some(BridgeError::NGreaterThanOne)
    );
    assert_eq!(
        b7::to_responses(&src, &cx).err(),
        Some(BridgeError::NGreaterThanOne)
    );
}

#[test]
fn b7_messages_injects_cap_truncates_stop_and_refuses_chat_only_params() {
    let table = EffortTable::default();
    let src = tc(json!({"stop": ["a", "b", "c", "d", "e"], "user": "u1"}));
    let (msgs, report) = b7::to_messages(&src, &cx(&table, caps(), Reject)).unwrap();
    let msgs = to_json(&msgs);
    assert_eq!(msgs["max_tokens"], json!(8192));
    assert_eq!(msgs["stop_sequences"], json!(["a", "b", "c", "d"]));
    assert_eq!(msgs["metadata"], json!({"user_id": "u1"}));
    assert!(has(&report, "stop", Fidelity::Lossy));
    assert!(has(&report, "max_tokens", Fidelity::Mapped));
    for field in ["seed", "presence_penalty", "frequency_penalty"] {
        let src = tc(obj(field, json!(1)));
        assert_r5(
            |p| b7::to_messages(&src, &cx(&table, caps(), p)),
            field,
            &format!("/{field}"),
        );
    }
    let src = tc(json!({"logit_bias": {"50256": -100}}));
    assert_r5(
        |p| b7::to_responses(&src, &cx(&table, caps(), p)),
        "logit_bias",
        "/logit_bias",
    );
    let src = tc(json!({"stop": "x"}));
    assert_r5(
        |p| b7::to_responses(&src, &cx(&table, caps(), p)),
        "stop",
        "/stop",
    );
}

// ---- B8 -------------------------------------------------------------------------------------

fn gc_text() -> Value {
    json!({"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
}

fn with(mut body: Value, extra: Value) -> Value {
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    body
}

#[test]
fn b8_text_inline_data_and_system_instruction_are_mapped() {
    let src = gcr(json!({
        "systemInstruction": {"parts": [{"text": "be brief"}]},
        "contents": [{"role": "user", "parts": [
            {"text": "look"},
            {"inlineData": {"mimeType": "image/png", "data": "QUJD"}}
        ]}]
    }));
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    let (chat, report) = b8::to_chat(&src, false, &cx).unwrap();
    assert_eq!(chat.model, MODEL);
    assert_eq!(
        to_json(&chat)["messages"],
        json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": "data:image/png;base64,QUJD"}
            ]}
        ])
    );
    assert!(has(&report, "contents.parts.inlineData", Fidelity::Mapped));
    assert!(has(&report, "systemInstruction", Fidelity::Mapped));
    let (msgs, _) = b8::to_messages(&src, false, &cx).unwrap();
    let msgs = to_json(&msgs);
    assert_eq!(
        msgs["system"],
        json!([{"type": "text", "text": "be brief"}])
    );
    assert_eq!(
        msgs["messages"][0]["content"][1],
        json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}})
    );
    let (resp, _) = b8::to_responses(&src, false, &cx).unwrap();
    assert_eq!(
        to_json(&resp)["input"][1]["content"][1],
        json!({"type": "input_image", "image_url": "data:image/png;base64,QUJD", "detail": "auto"})
    );
}

#[test]
fn b8_gs_uri_unsupported() {
    let table = EffortTable::default();
    for uri in [
        "gs://bucket/cat.png",
        "https://generativelanguage.googleapis.com/v1beta/files/abc",
    ] {
        let src = gcr(json!({"contents": [{"role": "user", "parts": [
            {"text": "what is this"},
            {"fileData": {"mimeType": "image/png", "fileUri": uri}}
        ]}]}));
        assert_r5(
            |p| b8::to_chat(&src, false, &cx(&table, caps(), p)),
            "contents.parts.fileData",
            "/messages/0/content/1",
        );
    }
    let src = gcr(json!({"contents": [{"role": "user", "parts": [
        {"fileData": {"mimeType": "image/png", "fileUri": "https://example.com/cat.png"}}
    ]}]}));
    let (chat, report) = b8::to_chat(&src, false, &cx(&table, caps(), Reject)).unwrap();
    assert_eq!(
        to_json(&chat)["messages"][0]["content"],
        json!([{"type": "image_url", "image_url": "https://example.com/cat.png"}])
    );
    assert!(has(&report, "contents.parts.fileData", Fidelity::Mapped));
}

#[test]
fn b8_candidate_count_follows_the_n_rule() {
    let src = gcr(with(
        gc_text(),
        json!({"generationConfig": {"candidateCount": 2}}),
    ));
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Drop);
    let (chat, report) = b8::to_chat(&src, false, &cx).unwrap();
    assert_eq!(to_json(&chat)["n"], json!(2));
    assert!(has(
        &report,
        "generationConfig.candidateCount",
        Fidelity::Mapped
    ));
    assert_eq!(
        b8::to_messages(&src, false, &cx).err(),
        Some(BridgeError::NGreaterThanOne)
    );
    assert_eq!(
        b8::to_responses(&src, false, &cx).err(),
        Some(BridgeError::NGreaterThanOne)
    );
}

#[test]
fn b8_topk_only_to_messages() {
    let src = gcr(with(gc_text(), json!({"generationConfig": {"topK": 40}})));
    let table = EffortTable::default();
    let top_k = ModelCaps {
        top_k: true,
        ..caps()
    };
    let (msgs, report) = b8::to_messages(&src, false, &cx(&table, top_k, Reject)).unwrap();
    assert_eq!(to_json(&msgs)["top_k"], json!(40));
    assert!(has(&report, "generationConfig.topK", Fidelity::Mapped));
    assert_r5(
        |p| b8::to_chat(&src, false, &cx(&table, top_k, p)),
        "generationConfig.topK",
        "/top_k",
    );
    assert_r5(
        |p| b8::to_responses(&src, false, &cx(&table, top_k, p)),
        "generationConfig.topK",
        "/top_k",
    );
    assert_r5(
        |p| b8::to_messages(&src, false, &cx(&table, caps(), p)),
        "generationConfig.topK",
        "/top_k",
    );
}

#[test]
fn b8_response_schema_maps_to_each_structured_output() {
    let src = gcr(with(
        gc_text(),
        json!({"generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {"type": "OBJECT", "properties": {"a": {"type": "STRING"}}, "propertyOrdering": ["a"]}
        }}),
    ));
    let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}});
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    let (chat, report) = b8::to_chat(&src, false, &cx).unwrap();
    assert_eq!(
        to_json(&chat)["response_format"],
        json!({"type": "json_schema", "json_schema": {"name": "response", "schema": schema}})
    );
    assert!(has(
        &report,
        "generationConfig.responseSchema",
        Fidelity::Mapped
    ));
    let (resp, _) = b8::to_responses(&src, false, &cx).unwrap();
    assert_eq!(
        to_json(&resp)["text"],
        json!({"format": {"type": "json_schema", "name": "response", "schema": schema}})
    );
    let (msgs, report) = b8::to_messages(&src, false, &cx).unwrap();
    let msgs = to_json(&msgs);
    assert_eq!(
        msgs["tool_choice"],
        json!({"type": "tool", "name": "json_tool_call"})
    );
    assert_eq!(msgs["tools"][0]["input_schema"], schema);
    assert!(has(
        &report,
        "generationConfig.responseSchema",
        Fidelity::Lossy
    ));
    let json_only = gcr(with(
        gc_text(),
        json!({"generationConfig": {"responseMimeType": "application/json"}}),
    ));
    let (chat, _) = b8::to_chat(&json_only, false, &cx).unwrap();
    assert_eq!(
        to_json(&chat)["response_format"],
        json!({"type": "json_object"})
    );
}

#[test]
fn b8_thinking_budget_maps_to_budget_or_tier() {
    let table = EffortTable::default();
    let reasoning = ModelCaps {
        reasoning: true,
        ..caps()
    };
    let src = gcr(with(
        gc_text(),
        json!({"generationConfig": {
            "maxOutputTokens": 9000, "thinkingConfig": {"thinkingBudget": 3000}
        }}),
    ));
    let (msgs, report) = b8::to_messages(&src, false, &cx(&table, reasoning, Reject)).unwrap();
    let msgs = to_json(&msgs);
    assert_eq!(
        msgs["thinking"],
        json!({"type": "enabled", "budget_tokens": 3000})
    );
    assert_eq!(msgs["max_tokens"], json!(9000));
    assert!(has(
        &report,
        "generationConfig.thinkingConfig.thinkingBudget",
        Fidelity::Mapped
    ));
    let (chat, _) = b8::to_chat(&src, false, &cx(&table, reasoning, Reject)).unwrap();
    assert_eq!(
        to_json(&chat)["reasoning_effort"],
        json!("medium"),
        "2048 <= 3000 < 4096"
    );
    let small = gcr(with(
        gc_text(),
        json!({"generationConfig": {
            "maxOutputTokens": 9000, "thinkingConfig": {"thinkingBudget": 100}
        }}),
    ));
    let (msgs, report) = b8::to_messages(&small, false, &cx(&table, reasoning, Reject)).unwrap();
    assert_eq!(to_json(&msgs)["thinking"]["budget_tokens"], json!(1024));
    assert!(has(
        &report,
        "generationConfig.thinkingConfig.thinkingBudget",
        Fidelity::Lossy
    ));
    let off = gcr(with(
        gc_text(),
        json!({"generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}}),
    ));
    let (msgs, _) = b8::to_messages(&off, false, &cx(&table, reasoning, Reject)).unwrap();
    assert_eq!(to_json(&msgs).get("thinking"), None);
    assert_r5(
        |p| b8::to_messages(&src, false, &cx(&table, caps(), p)),
        "generationConfig.thinkingConfig.thinkingBudget",
        "/thinking",
    );
}

#[test]
fn b8_safety_settings_unsupported_never_silent() {
    let src = gcr(with(
        gc_text(),
        json!({"safetySettings": [
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_LOW_AND_ABOVE"}
        ]}),
    ));
    let table = EffortTable::default();
    assert_r5(
        |p| b8::to_chat(&src, false, &cx(&table, caps(), p)),
        "safetySettings",
        "/safetySettings",
    );
    assert_r5(
        |p| b8::to_messages(&src, false, &cx(&table, caps(), p)),
        "safetySettings",
        "/safetySettings",
    );
    assert_r5(
        |p| b8::to_responses(&src, false, &cx(&table, caps(), p)),
        "safetySettings",
        "/safetySettings",
    );
}

#[test]
fn b8_cached_content_unsupported() {
    let src = gcr(with(
        gc_text(),
        json!({"cachedContent": "cachedContents/abc"}),
    ));
    let table = EffortTable::default();
    assert_r5(
        |p| b8::to_chat(&src, false, &cx(&table, caps(), p)),
        "cachedContent",
        "/cachedContent",
    );
}

#[test]
fn b8_function_declarations_and_calls_pair_by_name_and_order() {
    let src = gcr(json!({
        "tools": [{"functionDeclarations": [
            {"name": "get_weather", "description": "w", "parameters": {"type": "OBJECT", "properties": {"city": {"type": "STRING"}}}}
        ]}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
        "contents": [
            {"role": "user", "parts": [{"text": "weather in a and b"}]},
            {"role": "model", "parts": [
                {"functionCall": {"name": "get_weather", "args": {"city": "a"}}},
                {"functionCall": {"name": "get_weather", "args": {"city": "b"}}}
            ]},
            {"role": "user", "parts": [
                {"functionResponse": {"name": "get_weather", "response": {"t": 1}}},
                {"functionResponse": {"name": "get_weather", "response": {"t": 2}}}
            ]}
        ]
    }));
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    let (chat, report) = b8::to_chat(&src, false, &cx).unwrap();
    let chat = to_json(&chat);
    assert_eq!(
        chat["tools"],
        json!([{"type": "function", "function": {"name": "get_weather", "description": "w",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}])
    );
    assert_eq!(chat["tool_choice"], json!("required"));
    assert!(has(&report, "tools.functionDeclarations", Fidelity::Mapped));
    let calls = &chat["messages"][1]["tool_calls"];
    assert_eq!(calls[0]["id"], json!("call_0"));
    assert_eq!(calls[1]["id"], json!("call_1"));
    assert_eq!(calls[1]["function"]["arguments"], json!(r#"{"city":"b"}"#));
    assert_eq!(
        chat["messages"][2],
        json!({"role": "tool", "content": r#"{"t":1}"#, "tool_call_id": "call_0"})
    );
    assert_eq!(chat["messages"][3]["tool_call_id"], json!("call_1"));
    let (msgs, _) = b8::to_messages(&src, false, &cx).unwrap();
    let msgs = to_json(&msgs);
    assert_eq!(msgs["tool_choice"], json!({"type": "any"}));
    assert_eq!(msgs["messages"][1]["content"][0]["id"], json!("call_0"));
    assert_eq!(
        msgs["messages"][2]["content"][1]["tool_use_id"],
        json!("call_1")
    );
    let orphan = gcr(json!({"contents": [{"role": "user", "parts": [
        {"functionResponse": {"name": "nobody", "response": {}}}
    ]}]}));
    assert_eq!(
        b8::to_chat(&orphan, false, &cx).err(),
        Some(BridgeError::Malformed {
            field: "contents.parts.functionResponse".to_owned()
        })
    );
}

#[test]
fn b8_google_search_needs_a_builtin_tool_target() {
    let src = gcr(with(gc_text(), json!({"tools": [{"googleSearch": {}}]})));
    let table = EffortTable::default();
    let search = ModelCaps {
        web_search: true,
        ..caps()
    };
    let (msgs, report) = b8::to_messages(&src, false, &cx(&table, search, Reject)).unwrap();
    assert_eq!(to_json(&msgs)["tools"][0]["name"], json!("web_search"));
    assert!(has(&report, "tools.googleSearch", Fidelity::Mapped));
    let (resp, _) = b8::to_responses(&src, false, &cx(&table, search, Reject)).unwrap();
    assert_eq!(to_json(&resp)["tools"], json!([{"type": "web_search"}]));
    assert_r5(
        |p| b8::to_chat(&src, false, &cx(&table, search, p)),
        "tools.googleSearch",
        "/tools",
    );
    assert_r5(
        |p| b8::to_messages(&src, false, &cx(&table, caps(), p)),
        "tools.googleSearch",
        "/tools",
    );
    let code = gcr(with(gc_text(), json!({"tools": [{"codeExecution": {}}]})));
    assert_r5(
        |p| b8::to_responses(&code, false, &cx(&table, search, p)),
        "tools.codeExecution",
        "/tools",
    );
}

#[test]
fn b8_thought_parts_are_lossy_and_stream_comes_from_the_endpoint() {
    let src = gcr(json!({"contents": [
        {"role": "user", "parts": [{"text": "q"}]},
        {"role": "model", "parts": [{"text": "pondering", "thought": true}, {"text": "a", "thoughtSignature": "c2ln"}]}
    ]}));
    let table = EffortTable::default();
    let (chat, report) = b8::to_chat(&src, true, &cx(&table, caps(), Reject)).unwrap();
    let chat = to_json(&chat);
    assert_eq!(
        chat["messages"][1],
        json!({"role": "assistant", "content": "a"})
    );
    assert_eq!(chat["stream"], json!(true));
    assert_eq!(chat["stream_options"], json!({"include_usage": true}));
    assert!(has(&report, "contents.parts.thought", Fidelity::Lossy));
    assert!(has(
        &report,
        "contents.parts.thoughtSignature",
        Fidelity::Lossy
    ));
    assert!(!report.lossless());
}

// ---- B9 -------------------------------------------------------------------------------------

#[test]
fn b9_turns_and_steps_map_to_each_target() {
    let src = inter(json!({
        "system_instruction": "sys",
        "input": [
            {"role": "user", "content": [{"type": "text", "text": "q1"}]},
            {"type": "model_output", "content": [{"type": "text", "text": "a1"}]},
            {"role": "user", "content": "q2"}
        ],
        "generation_config": {"max_output_tokens": 50, "temperature": 0.2}
    }));
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    let (chat, report) = b9::to_chat(&src, &cx).unwrap();
    let chat = to_json(&chat);
    assert_eq!(
        chat["messages"],
        json!([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"}
        ])
    );
    assert_eq!(chat["max_completion_tokens"], json!(50));
    assert_eq!(chat["model"], json!(MODEL));
    assert!(has(&report, "input", Fidelity::Mapped));
    let (resp, _) = b9::to_responses(&src, &cx).unwrap();
    let resp = to_json(&resp);
    assert_eq!(
        resp["input"][2],
        json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "a1", "annotations": []}]})
    );
    assert_eq!(resp["max_output_tokens"], json!(50));
    let (msgs, _) = b9::to_messages(&src, &cx).unwrap();
    assert_eq!(to_json(&msgs)["max_tokens"], json!(50));
}

#[test]
fn b9_previous_interaction_id_is_expanded_before_the_bridge() {
    let src = inter(json!({"previous_interaction_id": "int_1"}));
    let table = EffortTable::default();
    assert_r5(
        |p| b9::to_responses(&src, &cx(&table, caps(), p)),
        "previous_interaction_id",
        "/previous_response_id",
    );
}

#[test]
fn b9_agent_unsupported() {
    let src: interactions::Request =
        parse(json!({"agent": "deep-research-pro-preview-12-2025", "input": "research x"}));
    let table = EffortTable::default();
    assert_r5(
        |p| b9::to_chat(&src, &cx(&table, caps(), p)),
        "agent",
        "/agent",
    );
    assert_r5(
        |p| b9::to_messages(&src, &cx(&table, caps(), p)),
        "agent",
        "/agent",
    );
    assert_r5(
        |p| b9::to_responses(&src, &cx(&table, caps(), p)),
        "agent",
        "/agent",
    );
}

#[test]
fn b9_background_unsupported() {
    let src = inter(json!({"background": true}));
    let table = EffortTable::default();
    assert_r5(
        |p| b9::to_responses(&src, &cx(&table, caps(), p)),
        "background",
        "/background",
    );
    assert_r5(
        |p| b9::to_chat(&src, &cx(&table, caps(), p)),
        "background",
        "/background",
    );
}

#[test]
fn b9_builtin_tools_follow_b8() {
    let src =
        inter(json!({"tools": [{"type": "google_search"}, {"type": "function", "name": "f"}]}));
    let table = EffortTable::default();
    let search = ModelCaps {
        web_search: true,
        ..caps()
    };
    let (resp, report) = b9::to_responses(&src, &cx(&table, search, Reject)).unwrap();
    assert_eq!(
        to_json(&resp)["tools"],
        json!([{"type": "function", "name": "f"}, {"type": "web_search"}])
    );
    assert!(has(&report, "tools.google_search", Fidelity::Mapped));
    assert_r5(
        |p| b9::to_chat(&src, &cx(&table, search, p)),
        "tools.google_search",
        "/web_search_options",
    );
    let code = inter(json!({"tools": [{"type": "code_execution"}]}));
    assert_r5(
        |p| b9::to_messages(&code, &cx(&table, search, p)),
        "tools.code_execution",
        "/tools",
    );
}

#[test]
fn b9_function_calls_and_results_keep_their_ids() {
    let src = inter(json!({"input": [
        {"role": "user", "content": "go"},
        {"role": "model", "content": [{"type": "thought", "signature": "c2ln"}, {"type": "function_call", "id": "fc 1", "name": "f", "arguments": {"x": 1}}]},
        {"role": "user", "content": [{"type": "function_result", "call_id": "fc 1", "name": "f", "result": "ok"}]}
    ]}));
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    let (resp, _) = b9::to_responses(&src, &cx).unwrap();
    let resp = to_json(&resp);
    assert_eq!(
        resp["input"][1],
        json!({"type": "function_call", "call_id": "fc 1", "name": "f", "arguments": r#"{"x":1}"#})
    );
    assert_eq!(
        resp["input"][2],
        json!({"type": "function_call_output", "call_id": "fc 1", "output": "ok"})
    );
    let (msgs, _) = b9::to_messages(&src, &cx).unwrap();
    let msgs = to_json(&msgs);
    let id = msgs["messages"][1]["content"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(
        id.starts_with("fc_1_"),
        "rewritten to Anthropic's id alphabet: {id}"
    );
    let (_, report) = b9::to_chat(&src, &cx).unwrap();
    assert!(has(&report, "input.thought", Fidelity::Lossy));
    assert_eq!(msgs["messages"][2]["content"][0]["tool_use_id"], json!(id));
}

// ---- B10 ------------------------------------------------------------------------------------

#[test]
fn b10_text_parts_and_identity_fields_are_mapped() {
    let src: a2a::MessageSendParams = parse(json!({"message": {
        "kind": "message", "role": "user", "messageId": "m1", "contextId": "ctx-1", "taskId": "t-1",
        "parts": [{"kind": "text", "text": "hello"}]
    }, "configuration": {"blocking": true, "historyLength": 3}}));
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    let (chat, report) = b10::to_chat(&src, &[], false, &cx).unwrap();
    assert_eq!(
        to_json(&chat)["messages"],
        json!([{"role": "user", "content": "hello"}])
    );
    for field in [
        "message.contextId",
        "message.taskId",
        "configuration.blocking",
        "configuration.historyLength",
    ] {
        assert!(has(&report, field, Fidelity::Mapped), "{field}: {report:?}");
    }
    assert!(report.lossless());
    let (msgs, _) = b10::to_messages(&src, &[], false, &cx).unwrap();
    assert_eq!(to_json(&msgs)["max_tokens"], json!(8192));
}

#[test]
fn b10_data_part_lossy_json_text() {
    let src = a2a_msg(
        json!([{"kind": "text", "text": "use this"}, {"kind": "data", "data": {"k": [1, 2]}}]),
    );
    let table = EffortTable::default();
    let (chat, report) = b10::to_chat(&src, &[], false, &cx(&table, caps(), Reject)).unwrap();
    assert_eq!(
        to_json(&chat)["messages"][0]["content"],
        json!([{"type": "text", "text": "use this"}, {"type": "text", "text": r#"{"k":[1,2]}"#}])
    );
    assert!(has(&report, "message.parts.data", Fidelity::Lossy));
    assert!(!report.lossless());
}

#[test]
fn b10_file_parts_become_image_or_pdf_blocks() {
    let src = a2a_msg(json!([
        {"kind": "file", "file": {"bytes": "UERG", "mimeType": "application/pdf", "name": "a.pdf"}},
        {"kind": "file", "file": {"uri": "https://example.com/c.png", "mimeType": "image/png"}}
    ]));
    let table = EffortTable::default();
    let both = ModelCaps {
        file_input: true,
        image_url_source: true,
        ..caps()
    };
    let (msgs, report) = b10::to_messages(&src, &[], false, &cx(&table, both, Reject)).unwrap();
    assert_eq!(
        to_json(&msgs)["messages"][0]["content"],
        json!([
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "UERG"}, "title": "a.pdf"},
            {"type": "image", "source": {"type": "url", "url": "https://example.com/c.png"}}
        ])
    );
    assert!(has(&report, "message.parts.file", Fidelity::Mapped));
    let (resp, _) = b10::to_responses(&src, &[], false, &cx(&table, both, Reject)).unwrap();
    assert_eq!(
        to_json(&resp)["input"][0]["content"][0],
        json!({"type": "input_file", "file_data": "data:application/pdf;base64,UERG", "filename": "a.pdf"})
    );
    let audio =
        a2a_msg(json!([{"kind": "file", "file": {"bytes": "AAAA", "mimeType": "audio/wav"}}]));
    assert_r5(
        |p| b10::to_chat(&audio, &[], false, &cx(&table, both, p)),
        "message.parts.file",
        "/messages/0",
    );
}

#[test]
fn b10_push_notification_unsupported() {
    let src: a2a::MessageSendParams = parse(json!({
        "message": {"kind": "message", "role": "user", "messageId": "m1", "parts": [{"kind": "text", "text": "hi"}]},
        "configuration": {"pushNotificationConfig": {"url": "https://client.example/hook"}}
    }));
    let table = EffortTable::default();
    assert_r5(
        |p| b10::to_chat(&src, &[], false, &cx(&table, caps(), p)),
        "configuration.pushNotificationConfig",
        "/configuration",
    );
}

#[test]
fn b10_message_stream_streams_the_target() {
    let src = a2a_msg(json!([{"kind": "text", "text": "hi"}]));
    let table = EffortTable::default();
    let (resp, report) = b10::to_responses(&src, &[], true, &cx(&table, caps(), Reject)).unwrap();
    assert_eq!(to_json(&resp)["stream"], json!(true));
    assert!(has(&report, "message_stream", Fidelity::Mapped));
    let (chat, _) = b10::to_chat(&src, &[], false, &cx(&table, caps(), Reject)).unwrap();
    assert_eq!(to_json(&chat).get("stream"), None);
}

#[test]
fn b10_part_without_kind_is_text_like_the_reference() {
    let src = a2a_msg(json!([{"text": "no kind"}, {"kind": "", "text": "empty kind"}]));
    let table = EffortTable::default();
    let (chat, report) = b10::to_chat(&src, &[], false, &cx(&table, caps(), Reject)).unwrap();
    assert_eq!(
        to_json(&chat)["messages"][0]["content"],
        json!([{"type": "text", "text": "no kind"}, {"type": "text", "text": "empty kind"}])
    );
    assert!(report.lossless());
    let unknown = a2a_msg(json!([{"kind": "text", "text": "hi"}, {"kind": "video", "uri": "x"}]));
    assert_r5(
        |p| b10::to_chat(&unknown, &[], false, &cx(&table, caps(), p)),
        "message.parts.video",
        "/messages/0/content/1",
    );
}

fn obj(field: &str, value: Value) -> Value {
    Value::Object([(field.to_owned(), value)].into_iter().collect())
}

// ---- E-T13-1 --------------------------------------------------------------------------------

fn bridged_b8(
    src: &gc::Request,
    cx: &litellm_app::bridge::BridgeCx<'_>,
) -> [(Value, LossyReport); 3] {
    let (chat, a) = b8::to_chat(src, false, cx).unwrap();
    let (msgs, b) = b8::to_messages(src, false, cx).unwrap();
    let (resp, c) = b8::to_responses(src, false, cx).unwrap();
    [
        (to_json(&chat), a),
        (to_json(&msgs), b),
        (to_json(&resp), c),
    ]
}

#[test]
fn b8_tool_choice_is_dropped_when_no_tool_remains() {
    let table = EffortTable::default();
    let src = gcr(with(
        gc_text(),
        json!({"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}),
    ));
    for (out, report) in bridged_b8(&src, &cx(&table, caps(), Reject)) {
        assert_eq!(out.get("tool_choice"), None);
        assert_eq!(out.get("tools"), None);
        assert!(has(
            &report,
            "toolConfig.functionCallingConfig",
            Fidelity::Lossy
        ));
    }
    let search_only = gcr(with(
        gc_text(),
        json!({"tools": [{"googleSearch": {}}],
               "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}),
    ));
    for (out, report) in bridged_b8(&search_only, &cx(&table, caps(), Drop)) {
        assert_eq!(out.get("tool_choice"), None, "search dropped: {out}");
        assert!(has(&report, "tools.googleSearch", Fidelity::Unsupported));
    }
    let search = ModelCaps {
        web_search: true,
        ..caps()
    };
    let [_, (msgs, _), (resp, _)] = bridged_b8(&search_only, &cx(&table, search, Drop));
    assert_eq!(msgs["tool_choice"], json!({"type": "any"}));
    assert_eq!(resp["tool_choice"], json!("required"));
    assert_eq!(resp["tools"], json!([{"type": "web_search"}]));
}

#[test]
fn b9_named_tool_must_be_declared() {
    let table = EffortTable::default();
    let ghost = inter(json!({
        "tools": [{"type": "function", "name": "real"}],
        "generation_config": {"tool_choice": {"allowed_tools": {"mode": "any", "tools": ["ghost"]}}}
    }));
    let malformed = Some(BridgeError::Malformed {
        field: "generation_config.tool_choice".to_owned(),
    });
    let cx = cx(&table, caps(), Reject);
    assert_eq!(b9::to_chat(&ghost, &cx).err(), malformed);
    assert_eq!(b9::to_messages(&ghost, &cx).err(), malformed);
    assert_eq!(b9::to_responses(&ghost, &cx).err(), malformed);
    let none_declared = inter(json!({
        "generation_config": {"tool_choice": {"allowed_tools": {"mode": "any", "tools": ["ghost"]}}}
    }));
    assert_eq!(b9::to_messages(&none_declared, &cx).err(), malformed);
    let declared = inter(json!({
        "tools": [{"type": "function", "name": "real"}],
        "generation_config": {"tool_choice": {"allowed_tools": {"mode": "any", "tools": ["real"]}}}
    }));
    let (chat, _) = b9::to_chat(&declared, &cx).unwrap();
    assert_eq!(
        to_json(&chat)["tool_choice"],
        json!({"type": "function", "function": {"name": "real"}})
    );
    let (msgs, _) = b9::to_messages(&declared, &cx).unwrap();
    assert_eq!(
        to_json(&msgs)["tool_choice"],
        json!({"type": "tool", "name": "real"})
    );
    let (resp, _) = b9::to_responses(&declared, &cx).unwrap();
    assert_eq!(
        to_json(&resp)["tool_choice"],
        json!({"type": "function", "name": "real"})
    );
}

#[test]
fn b9_any_without_tools_sends_no_tool_choice() {
    let table = EffortTable::default();
    let src = inter(json!({"generation_config": {"tool_choice": "any"}}));
    let cx = cx(&table, caps(), Reject);
    let (chat, report) = b9::to_chat(&src, &cx).unwrap();
    assert_eq!(to_json(&chat).get("tool_choice"), None);
    assert!(has(
        &report,
        "generation_config.tool_choice",
        Fidelity::Lossy
    ));
    let (msgs, _) = b9::to_messages(&src, &cx).unwrap();
    assert_eq!(to_json(&msgs).get("tool_choice"), None);
    let (resp, _) = b9::to_responses(&src, &cx).unwrap();
    assert_eq!(to_json(&resp).get("tool_choice"), None);
}

#[test]
fn messages_target_never_gets_empty_text_blocks_or_system() {
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    let b8_src = gcr(json!({
        "systemInstruction": {"parts": [{"text": ""}, {"text": "  "}]},
        "contents": [
            {"role": "user", "parts": [{"text": ""}, {"text": "hi"}]},
            {"role": "model", "parts": [{"text": ""}, {"text": "ok"}]},
            {"role": "user", "parts": [{"text": ""}]}
        ]
    }));
    let (msgs, _) = b8::to_messages(&b8_src, false, &cx).unwrap();
    let msgs = to_json(&msgs);
    assert_eq!(msgs.get("system"), None);
    assert_eq!(
        msgs["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}
        ])
    );
    let b9_src = inter(json!({
        "system_instruction": "",
        "input": [{"type": "text"}, {"type": "text", "text": "hi"}]
    }));
    let (msgs, _) = b9::to_messages(&b9_src, &cx).unwrap();
    let msgs = to_json(&msgs);
    assert_eq!(msgs.get("system"), None);
    assert_eq!(
        msgs["messages"],
        json!([{"role": "user", "content": [{"type": "text", "text": "hi"}]}])
    );
    let (chat, _) = b9::to_chat(&b9_src, &cx).unwrap();
    assert_eq!(
        to_json(&chat)["messages"][1]["content"][0],
        json!({"type": "text", "text": ""}),
        "other targets keep the empty text"
    );
}

#[test]
fn b7_empty_prompt_leaves_nothing_to_send_to_messages() {
    let table = EffortTable::default();
    assert_eq!(
        b7::to_messages(&tc(json!({"prompt": ""})), &cx(&table, caps(), Reject)).err(),
        Some(BridgeError::Malformed {
            field: "messages".to_owned()
        })
    );
}

#[test]
fn b8_thinking_drops_temperature_and_top_k() {
    let table = EffortTable::default();
    let both = ModelCaps {
        reasoning: true,
        top_k: true,
        ..caps()
    };
    let thinking = |temperature: Value| {
        gcr(with(
            gc_text(),
            json!({"generationConfig": {
                "temperature": temperature, "topK": 40, "maxOutputTokens": 9000,
                "thinkingConfig": {"thinkingBudget": 3000}
            }}),
        ))
    };
    let (msgs, report) =
        b8::to_messages(&thinking(json!(0.7)), false, &cx(&table, both, Reject)).unwrap();
    let msgs = to_json(&msgs);
    assert_eq!(msgs["thinking"]["budget_tokens"], json!(3000));
    assert_eq!(msgs.get("temperature"), None);
    assert_eq!(msgs.get("top_k"), None);
    assert!(has(&report, "temperature", Fidelity::Lossy));
    assert!(has(&report, "generationConfig.topK", Fidelity::Lossy));
    assert!(!has(&report, "generationConfig.topK", Fidelity::Mapped));
    let (msgs, _) =
        b8::to_messages(&thinking(json!(1.0)), false, &cx(&table, both, Reject)).unwrap();
    assert_eq!(to_json(&msgs)["temperature"], json!(1.0));
    let plain = gcr(with(
        gc_text(),
        json!({"generationConfig": {"temperature": 0.7, "topK": 40}}),
    ));
    let (msgs, report) = b8::to_messages(&plain, false, &cx(&table, both, Reject)).unwrap();
    let msgs = to_json(&msgs);
    assert_eq!(
        (msgs["temperature"].clone(), msgs["top_k"].clone()),
        (json!(0.7), json!(40))
    );
    assert!(has(&report, "generationConfig.topK", Fidelity::Mapped));
}

#[test]
fn unforwarded_fields_are_lossy_not_mapped() {
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    let src = gcr(with(
        gc_text(),
        json!({"store": true,
               "generationConfig": {"thinkingConfig": {"includeThoughts": true}}}),
    ));
    let (_, report) = b8::to_chat(&src, false, &cx).unwrap();
    for field in ["store", "generationConfig.thinkingConfig.includeThoughts"] {
        assert!(has(&report, field, Fidelity::Lossy), "{field}: {report:?}");
        assert!(
            !has(&report, field, Fidelity::Mapped),
            "{field}: {report:?}"
        );
    }
    let src = inter(json!({
        "store": true,
        "generation_config": {"thinking_summaries": "auto"}
    }));
    let (_, report) = b9::to_chat(&src, &cx).unwrap();
    for field in ["store", "generation_config.thinking_summaries"] {
        assert!(has(&report, field, Fidelity::Lossy), "{field}: {report:?}");
        assert!(
            !has(&report, field, Fidelity::Mapped),
            "{field}: {report:?}"
        );
    }
}

fn history() -> Vec<a2a::Message> {
    parse(json!([
        {"kind": "message", "role": "user", "messageId": "h1", "parts": [{"kind": "text", "text": "first question"}]},
        {"kind": "message", "role": "agent", "messageId": "h2", "parts": [{"kind": "text", "text": "first answer"}]}
    ]))
}

#[test]
fn b10_history_precedes_the_new_message() {
    let src = a2a_msg(json!([{"kind": "text", "text": "follow up"}]));
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    let history = history();
    let (chat, _) = b10::to_chat(&src, &history, false, &cx).unwrap();
    assert_eq!(
        to_json(&chat)["messages"],
        json!([
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "follow up"}
        ])
    );
    let (msgs, _) = b10::to_messages(&src, &history, false, &cx).unwrap();
    assert_eq!(
        to_json(&msgs)["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "first question"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "first answer"}]},
            {"role": "user", "content": [{"type": "text", "text": "follow up"}]}
        ])
    );
    let (resp, _) = b10::to_responses(&src, &history, false, &cx).unwrap();
    assert_eq!(
        to_json(&resp)["input"].as_array().map(|items| items
            .iter()
            .map(|item| item["role"].clone())
            .collect::<Vec<_>>()),
        Some(vec![json!("user"), json!("assistant"), json!("user")])
    );
}

#[test]
fn b10_history_is_read_under_the_same_rules() {
    let src = a2a_msg(json!([{"kind": "text", "text": "follow up"}]));
    let table = EffortTable::default();
    let bad: Vec<a2a::Message> = parse(json!([
        {"kind": "message", "role": "system", "messageId": "h1", "parts": [{"kind": "text", "text": "x"}]}
    ]));
    assert_eq!(
        b10::to_chat(&src, &bad, false, &cx(&table, caps(), Reject)).err(),
        Some(BridgeError::Malformed {
            field: "message.role".to_owned()
        })
    );
}

#[test]
fn b10_kindless_part_with_non_string_text_is_malformed() {
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    for (part, field) in [
        (json!({"text": ["a"]}), "message.parts.text"),
        (json!({"kind": "", "text": 5}), "message.parts.text"),
    ] {
        assert_eq!(
            b10::to_chat(&a2a_msg(json!([part])), &[], false, &cx).err(),
            Some(BridgeError::Malformed {
                field: field.to_owned()
            }),
            "{field}"
        );
    }
}

#[test]
fn messages_target_reports_the_empty_text_it_skips() {
    let table = EffortTable::default();
    let cx = cx(&table, caps(), Reject);
    let b8_src = gcr(json!({
        "systemInstruction": {"parts": [{"text": ""}]},
        "contents": [{"role": "user", "parts": [{"text": ""}, {"text": "hi"}]}]
    }));
    let (_, report) = b8::to_messages(&b8_src, false, &cx).unwrap();
    assert!(has(&report, "messages.content", Fidelity::Lossy));
    assert!(has(&report, "system", Fidelity::Lossy));
}

#[test]
fn b8_thinking_keeps_top_p_only_inside_the_allowed_band() {
    let table = EffortTable::default();
    let reasoning = ModelCaps {
        reasoning: true,
        ..caps()
    };
    for (top_p, kept) in [(0.5, false), (0.97, true)] {
        let src = gcr(with(
            gc_text(),
            json!({"generationConfig": {
                "topP": top_p, "maxOutputTokens": 9000,
                "thinkingConfig": {"thinkingBudget": 3000}
            }}),
        ));
        let (msgs, report) = b8::to_messages(&src, false, &cx(&table, reasoning, Reject)).unwrap();
        let msgs = to_json(&msgs);
        assert!(msgs.get("thinking").is_some());
        assert_eq!(msgs.get("top_p").is_some(), kept, "top_p {top_p}");
        assert_eq!(has(&report, "top_p", Fidelity::Lossy), !kept);
    }
}
