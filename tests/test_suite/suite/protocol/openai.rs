use super::{assert_round_trip, keys, names, parse};
use litellm_protocol::{
    Extra, chat, completions, embeddings, models, responses,
    sse::{self, DONE},
};
use serde_json::{Value, json};

#[test]
fn chat_request_keeps_unknown_fields_in_extra() {
    let wire = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "foo": {"x": 1}
    });
    let request: chat::Request = parse(wire.clone());
    let extra: &Extra = &request.extra;
    assert_eq!(extra["foo"], json!({"x": 1}));
    assert_eq!(extra.len(), 1);
    let again = serde_json::to_value(&request).unwrap();
    assert_eq!(keys(&again), keys(&wire));
    assert_eq!(again["foo"], json!({"x": 1}));
}

#[test]
fn chat_known_fields_cover_openai_params() {
    for field in [
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "seed",
        "stream",
        "stream_options",
        "user",
        "n",
        "reasoning_effort",
        "logprobs",
        "top_logprobs",
        "logit_bias",
        "presence_penalty",
        "frequency_penalty",
        "metadata",
        "store",
        "service_tier",
        "modalities",
        "audio",
        "prediction",
        "web_search_options",
    ] {
        assert!(
            chat::Request::KNOWN_FIELDS.contains(&field),
            "KNOWN_FIELDS lacks {field}"
        );
    }
}

#[test]
fn chat_known_fields_match_struct_fields() {
    let wire = json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 100,
        "max_completion_tokens": 200,
        "stop": ["a", "b"],
        "n": 1,
        "stream": true,
        "stream_options": {"include_usage": true},
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "tool_choice": "auto",
        "parallel_tool_calls": false,
        "response_format": {"type": "json_object"},
        "seed": 7,
        "user": "u1",
        "reasoning_effort": "high",
        "logprobs": true,
        "top_logprobs": 3,
        "logit_bias": {"50256": -100},
        "presence_penalty": 0.5,
        "frequency_penalty": 0.25,
        "metadata": {"k": "v"},
        "store": true,
        "service_tier": "auto",
        "modalities": ["text", "audio"],
        "audio": {"voice": "alloy", "format": "wav"},
        "prediction": {"type": "content", "content": "p"},
        "web_search_options": {"search_context_size": "low"}
    });
    let request: chat::Request = parse(wire.clone());
    assert!(request.extra.is_empty());
    let known = names(chat::Request::KNOWN_FIELDS);
    assert_eq!(keys(&serde_json::to_value(&request).unwrap()), known);
    assert_eq!(keys(&wire), known);
}

#[test]
fn completions_known_fields_match_struct_fields() {
    let wire = json!({
        "model": "m", "prompt": "p", "suffix": "s", "max_tokens": 5, "temperature": 1.0,
        "top_p": 1.0, "n": 1, "stream": false, "stream_options": {"include_usage": true},
        "logprobs": 2, "echo": true, "stop": "x", "presence_penalty": 0.0,
        "frequency_penalty": 0.0, "best_of": 1, "logit_bias": {"1": 1}, "seed": 3, "user": "u"
    });
    let request: completions::Request = parse(wire.clone());
    assert!(request.extra.is_empty());
    let known = names(completions::Request::KNOWN_FIELDS);
    assert_eq!(keys(&serde_json::to_value(&request).unwrap()), known);
    assert_eq!(keys(&wire), known);
}

#[test]
fn embeddings_known_fields_match_struct_fields() {
    let wire = json!({
        "model": "m", "input": "hello", "encoding_format": "base64", "dimensions": 256, "user": "u"
    });
    let request: embeddings::Request = parse(wire.clone());
    assert!(request.extra.is_empty());
    let known = names(embeddings::Request::KNOWN_FIELDS);
    assert_eq!(keys(&serde_json::to_value(&request).unwrap()), known);
    assert_eq!(keys(&wire), known);
}

#[test]
fn responses_known_fields_match_struct_fields() {
    let wire = json!({
        "model": "m", "input": "hi", "instructions": "be brief", "previous_response_id": "resp_1",
        "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}, "strict": true}],
        "tool_choice": "auto", "parallel_tool_calls": true, "temperature": 0.5, "top_p": 0.9,
        "max_output_tokens": 64, "max_tool_calls": 2, "stream": true,
        "stream_options": {"include_obfuscation": false}, "store": false, "metadata": {"k": "v"},
        "reasoning": {"effort": "medium", "summary": "auto"}, "text": {"format": {"type": "text"}},
        "truncation": "auto", "include": ["reasoning.encrypted_content"], "user": "u",
        "service_tier": "auto", "background": false, "conversation": "conv_1",
        "prompt_cache_key": "k", "safety_identifier": "s"
    });
    let request: responses::Request = parse(wire.clone());
    assert!(request.extra.is_empty());
    let known = names(responses::Request::KNOWN_FIELDS);
    assert_eq!(keys(&serde_json::to_value(&request).unwrap()), known);
    assert_eq!(keys(&wire), known);
}

#[test]
fn chat_stop_tool_choice_and_response_format_forms() {
    let one: chat::Request = serde_json::from_str(
        r#"{"model":"m","messages":[],"stop":"END","tool_choice":"required",
        "response_format":{"type":"json_schema","json_schema":{"name":"out","strict":true,
        "schema":{"type":"object","properties":{"a":{"type":"number"}}}}}}"#,
    )
    .unwrap();
    assert!(matches!(one.stop, Some(chat::Stop::One(ref s)) if s == "END"));
    assert!(matches!(one.tool_choice, Some(chat::ToolChoice::Mode(ref m)) if m == "required"));
    let format = one.response_format.unwrap();
    assert_eq!(format.kind, "json_schema");
    let schema = format.json_schema.unwrap();
    assert_eq!(schema.name, "out");
    assert_eq!(
        schema.schema.as_deref().map(|raw| raw.get()),
        Some(r#"{"type":"object","properties":{"a":{"type":"number"}}}"#)
    );

    let many: chat::Request = parse(json!({
        "model": "m", "messages": [], "stop": ["a", "b"],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
    }));
    assert!(matches!(many.stop, Some(chat::Stop::Many(ref v)) if v.len() == 2));
    let Some(chat::ToolChoice::Named(named)) = many.tool_choice else {
        panic!("expected named tool choice");
    };
    assert_eq!(named.function.name, "get_weather");
}

#[test]
fn chat_message_content_parses_text_and_parts_on_demand() {
    let request: chat::Request = parse(json!({
        "model": "m",
        "messages": [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "https://example.test/a.png", "detail": "low"}},
                {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
                {"type": "file", "file": {"file_id": "file-1"}}
            ]},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{\"x\":1}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "42"}
        ]
    }));
    let [system, user, assistant, tool] = request.messages.as_slice() else {
        panic!("four messages");
    };
    assert!(matches!(
        system.parsed_content().unwrap(),
        Some(chat::Content::Text(ref t)) if t == "be terse"
    ));
    let Some(chat::Content::Parts(parts)) = user.parsed_content().unwrap() else {
        panic!("parts");
    };
    assert!(
        matches!(parts[0], chat::ContentPart::Text { ref text, .. } if text == "what is this?")
    );
    assert!(matches!(parts[1], chat::ContentPart::ImageUrl { .. }));
    assert!(matches!(parts[2], chat::ContentPart::InputAudio { .. }));
    assert!(matches!(parts[3], chat::ContentPart::File { .. }));
    assert!(assistant.parsed_content().unwrap().is_none());
    let calls = assistant.tool_calls.as_ref().unwrap();
    assert_eq!(calls[0].function.arguments, "{\"x\":1}");
    assert_eq!(tool.tool_call_id.as_deref(), Some("call_1"));
}

#[test]
fn chat_message_new_serializes_content() {
    let message = chat::Message::new("user", &chat::Content::Text("hi".into())).unwrap();
    assert_eq!(
        serde_json::to_value(&message).unwrap(),
        json!({"role": "user", "content": "hi"})
    );
}

#[test]
fn chat_response_with_usage_details_and_extension_fields() {
    assert_round_trip::<chat::Response>(json!({
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1730000000, "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "tool_calls": [{"id": "call_1", "type": "function",
                    "function": {"name": "f", "arguments": "{}"}}],
                "reasoning_content": "thinking",
                "thinking_blocks": [
                    {"type": "thinking", "thinking": "hm", "signature": "sig=="},
                    {"type": "redacted_thinking", "data": "enc"}
                ]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {
            "prompt_tokens": 19, "completion_tokens": 10, "total_tokens": 29,
            "prompt_tokens_details": {"cached_tokens": 4, "audio_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 3, "audio_tokens": 0,
                "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}
        },
        "system_fingerprint": "fp_1", "service_tier": "default", "citations": ["https://a.test"]
    }));
}

#[test]
fn chat_chunks_cover_delta_tool_calls_and_usage_only_tail() {
    assert_round_trip::<chat::Chunk>(json!({
        "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "he"}}]
    }));
    assert_round_trip::<chat::Chunk>(json!({
        "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1",
            "type": "function", "function": {"name": "f", "arguments": "{\"a\""}}]}}]
    }));
    assert_round_trip::<chat::Chunk>(json!({
        "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    }));
    assert_round_trip::<chat::Chunk>(
        json!({"choices": [{"index": 0, "delta": {"reasoning_content": "x"}}]}),
    );
}

#[test]
fn completions_prompt_forms() {
    let text: completions::Request = parse(json!({"model": "m", "prompt": "hello"}));
    assert!(matches!(text.prompt, completions::Prompt::Text(ref s) if s == "hello"));
    let texts: completions::Request = parse(json!({"model": "m", "prompt": ["a", "b"]}));
    assert!(matches!(texts.prompt, completions::Prompt::Texts(ref v) if v == &["a", "b"]));
    let tokens: completions::Request = parse(json!({"model": "m", "prompt": [1, 2, 3]}));
    assert!(matches!(tokens.prompt, completions::Prompt::Tokens(ref v) if v == &[1, 2, 3]));
    let arrays: completions::Request = parse(json!({"model": "m", "prompt": [[1, 2], [3]]}));
    assert!(matches!(arrays.prompt, completions::Prompt::TokenArrays(ref v) if v.len() == 2));
    for wire in [
        json!({"model": "m", "prompt": "hello"}),
        json!({"model": "m", "prompt": ["a", "b"]}),
        json!({"model": "m", "prompt": [1, 2, 3]}),
        json!({"model": "m", "prompt": [[1, 2], [3]]}),
    ] {
        assert_round_trip::<completions::Request>(wire);
    }
}

#[test]
fn completions_response_and_chunk() {
    assert_round_trip::<completions::Response>(json!({
        "id": "cmpl-1", "object": "text_completion", "created": 1, "model": "m",
        "choices": [{"text": "hi", "index": 0, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    }));
    assert_round_trip::<completions::Chunk>(json!({
        "id": "cmpl-1", "object": "text_completion", "created": 1, "model": "m",
        "choices": [{"text": "h", "index": 0}]
    }));
}

#[test]
fn embeddings_input_forms() {
    let text: embeddings::Request = parse(json!({"model": "m", "input": "hello"}));
    assert!(matches!(text.input, embeddings::Input::Text(ref s) if s == "hello"));
    let texts: embeddings::Request = parse(json!({"model": "m", "input": ["a", "b"]}));
    assert!(matches!(texts.input, embeddings::Input::Texts(ref v) if v.len() == 2));
    let tokens: embeddings::Request = parse(json!({"model": "m", "input": [1, 2]}));
    assert!(matches!(tokens.input, embeddings::Input::Tokens(ref v) if v == &[1, 2]));
    let arrays: embeddings::Request =
        parse(json!({"model": "m", "input": [[1], [2, 3]], "encoding_format": "float"}));
    assert!(matches!(arrays.input, embeddings::Input::TokenArrays(ref v) if v.len() == 2));
    assert_eq!(
        arrays.encoding_format,
        Some(embeddings::EncodingFormat::Float)
    );
    let b64: embeddings::Request =
        parse(json!({"model": "m", "input": "x", "encoding_format": "base64", "dimensions": 8}));
    assert_eq!(
        b64.encoding_format,
        Some(embeddings::EncodingFormat::Base64)
    );
    assert_eq!(b64.dimensions, Some(8));
}

#[test]
fn embeddings_response_float_and_base64() {
    assert_round_trip::<embeddings::Response>(json!({
        "object": "list", "model": "text-embedding-3-small",
        "data": [
            {"object": "embedding", "index": 0, "embedding": [0.0023064255, -0.009327292, 0.5]},
            {"object": "embedding", "index": 1, "embedding": "AACAPwAAAEA="}
        ],
        "usage": {"prompt_tokens": 8, "total_tokens": 8}
    }));
}

#[test]
fn responses_input_items_roundtrip() {
    let text: responses::Request = parse(json!({"model": "m", "input": "hello"}));
    assert!(matches!(text.input, Some(responses::Input::Text(ref s)) if s == "hello"));

    let wire = json!({
        "model": "gpt-5",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "s"}],
                "encrypted_content": "gAAAAAB-opaque"},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_weather",
                "arguments": "{\"city\":\"Paris\"}", "status": "completed"},
            {"type": "function_call_output", "call_id": "call_1", "output": "12C"},
            {"type": "item_reference", "id": "msg_9"}
        ]
    });
    let request: responses::Request = parse(wire.clone());
    let Some(responses::Input::Items(items)) = &request.input else {
        panic!("items");
    };
    assert!(matches!(items[0], responses::InputItem::Message(_)));
    let responses::InputItem::Reasoning(reasoning) = &items[1] else {
        panic!("reasoning");
    };
    assert_eq!(
        reasoning.encrypted_content.as_deref(),
        Some("gAAAAAB-opaque")
    );
    assert!(matches!(items[2], responses::InputItem::FunctionCall(_)));
    let responses::InputItem::FunctionCallOutput(output) = &items[3] else {
        panic!("function_call_output");
    };
    assert_eq!(output.call_id, "call_1");
    assert!(matches!(items[4], responses::InputItem::Other(_)));
    assert_eq!(serde_json::to_value(&request).unwrap(), wire);
}

#[test]
fn responses_untyped_easy_message_input_is_a_message() {
    let request: responses::Request = parse(json!({
        "model": "m", "input": [{"role": "user", "content": "hi"}]
    }));
    let Some(responses::Input::Items(items)) = request.input else {
        panic!("items");
    };
    let responses::InputItem::Message(message) = &items[0] else {
        panic!("message");
    };
    assert_eq!(message.role, "user");
}

#[test]
fn responses_response_keeps_unknown_output_items_and_usage_details() {
    let wire = json!({
        "id": "resp_1", "object": "response", "created_at": 1730000000, "status": "completed",
        "model": "gpt-5",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"},
            {"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                "content": [{"type": "output_text", "text": "hi", "annotations": []}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f", "arguments": "{}"},
            {"type": "web_search_call", "id": "ws_1", "status": "completed",
                "action": {"type": "search", "query": "q"}}
        ],
        "usage": {
            "input_tokens": 10, "input_tokens_details": {"cached_tokens": 2},
            "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 1},
            "total_tokens": 15
        },
        "parallel_tool_calls": true
    });
    let response: responses::Response = parse(wire.clone());
    assert!(matches!(
        response.output[0],
        responses::OutputItem::Reasoning(_)
    ));
    assert!(matches!(
        response.output[1],
        responses::OutputItem::Message(_)
    ));
    assert!(matches!(
        response.output[2],
        responses::OutputItem::FunctionCall(_)
    ));
    assert!(matches!(
        response.output[3],
        responses::OutputItem::Other(_)
    ));
    assert_eq!(
        response.usage.value().and_then(|u| u.total_tokens),
        Some(15)
    );
    assert_eq!(serde_json::to_value(&response).unwrap(), wire);
}

#[test]
fn responses_stream_events_keep_payload_and_classify_terminals() {
    for wire in [
        json!({"type": "response.output_text.delta", "delta": "hello", "sequence_number": 3, "item_id": "msg_1"}),
        json!({"type": "future.event", "payload": {"items": [1, null]}}),
        json!({"type": "response.completed", "response": {"id": "r", "output": []}}),
    ] {
        assert_round_trip::<responses::StreamEvent>(wire);
    }
    let kinds = [
        ("response.completed", true, false),
        ("response.incomplete", true, true),
        ("response.failed", true, true),
        ("error", true, true),
        ("response.created", false, false),
        ("response.output_text.delta", false, false),
        ("response.mcp_call.failed", false, false),
    ];
    for (name, terminal, failure) in kinds {
        let event: responses::StreamEvent = parse(json!({"type": name}));
        assert_eq!(event.is_terminal(), terminal, "{name}");
        assert_eq!(event.is_failure(), failure, "{name}");
    }
}

#[test]
fn models_list_carries_x_litellm_extension() {
    let wire = json!({
        "object": "list",
        "data": [{
            "id": "gpt-4o", "object": "model", "created": 1715367049, "owned_by": "openai",
            "x_litellm": {
                "mode": "chat", "max_input_tokens": 128000, "max_output_tokens": 16384,
                "input_cost_per_mtok": 2.5, "output_cost_per_mtok": 10.0,
                "supported_reasoning_efforts": ["low", "medium", "high"],
                "capabilities": {"supports_vision": true, "supports_function_calling": true}
            }
        }, {"id": "plain", "object": "model", "created": 1, "owned_by": "org"}]
    });
    let list: models::ModelList = parse(wire.clone());
    let info: &models::LitellmModelInfo = list.data[0].x_litellm.as_ref().unwrap();
    assert_eq!(info.mode.as_deref(), Some("chat"));
    assert_eq!(info.max_input_tokens, Some(128000));
    assert!(list.data[1].x_litellm.is_none());
    assert_eq!(serde_json::to_value(&list).unwrap(), wire);
    let one: models::Model = parse(wire["data"][1].clone());
    assert_eq!(one.id, "plain");
}

#[test]
fn large_body_parses_once() {
    let text = format!("é\\u00e9\\n{}", "x".repeat(1024 * 1024));
    let wire = format!(
        r#"{{"model":"m","messages":[{{"role":"user","content":"{text}"}}],"temperature":0.5}}"#
    );
    let request: chat::Request = serde_json::from_str(&wire).unwrap();
    let raw = request.messages[0].content.value().unwrap();
    assert_eq!(raw.get(), format!("\"{text}\""));
    assert!(raw.get().len() > 1024 * 1024);
    assert_eq!(serde_json::to_string(&request).unwrap(), wire);
}

#[test]
fn sse_encoding_frames_events_and_done() {
    assert_eq!(
        sse::encode_event(None, r#"{"a":1}"#).unwrap().as_ref(),
        b"data: {\"a\":1}\n\n"
    );
    assert_eq!(
        sse::encode_event(Some("message_start"), "{}")
            .unwrap()
            .as_ref(),
        b"event: message_start\ndata: {}\n\n"
    );
    assert_eq!(
        sse::encode_event(None, "a\nb\r\nc").unwrap().as_ref(),
        b"data: a\ndata: b\ndata: c\n\n"
    );
    assert!(sse::encode_event(Some("x\ny"), "d").is_err());
    assert!(sse::encode_event(Some("x\ry"), "d").is_err());
    assert_eq!(DONE, b"data: [DONE]\n\n");
}

#[test]
fn sse_encoding_treats_each_line_break_form_as_one_line_end() {
    assert_eq!(
        sse::encode_event(None, "a\n\rb\r\n\r\nc").unwrap().as_ref(),
        b"data: a\ndata: \ndata: b\ndata: \ndata: c\n\n"
    );
    assert_eq!(sse::encode_event(None, "").unwrap().as_ref(), b"data: \n\n");
}

#[test]
fn chat_request_from_value() {
    let wire = json!({
        "model": "m",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        "tools": [{"type": "function", "function": {"name": "f",
            "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "o",
            "schema": {"type": "object"}}}
    });
    let request: chat::Request = serde_json::from_value(wire.clone()).unwrap();
    let content = request.messages[0].content.value().unwrap();
    assert_eq!(content.get(), r#"[{"text":"hi","type":"text"}]"#);
    let tools = request.tools.as_ref().unwrap();
    let parameters = tools[0]
        .function
        .as_ref()
        .unwrap()
        .parameters
        .as_deref()
        .unwrap();
    assert_eq!(
        parameters.get(),
        r#"{"properties":{"a":{"type":"string"}},"type":"object"}"#
    );
    let schema = request
        .response_format
        .as_ref()
        .unwrap()
        .json_schema
        .as_ref()
        .unwrap()
        .schema
        .as_deref()
        .unwrap();
    assert_eq!(schema.get(), r#"{"type":"object"}"#);
    assert_eq!(serde_json::to_value(&request).unwrap(), wire);
}

#[test]
fn chat_document_part_uses_shared_content_source() {
    let parts: Vec<chat::ContentPart> = parse(json!([
        {"type": "document",
         "source": {"type": "text", "media_type": "text/plain", "data": "doc"},
         "title": "T", "context": "C", "citations": {"enabled": true}},
        {"type": "document", "source": {"type": "url", "url": "https://example.test/a.pdf"}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}}
    ]));
    let chat::ContentPart::Document {
        source,
        title,
        citations,
        ..
    } = &parts[0]
    else {
        panic!("document");
    };
    assert!(
        matches!(**source, litellm_protocol::ContentSource::Text { ref data, .. } if data == "doc")
    );
    assert_eq!(title.as_deref(), Some("T"));
    assert_eq!(citations.as_ref().unwrap().enabled, Some(true));
    assert_eq!(
        serde_json::to_value(&parts).unwrap()[1],
        json!({"type": "document", "source": {"type": "url", "url": "https://example.test/a.pdf"}})
    );
}

#[test]
fn absent_usage_counts_stay_absent() {
    let chunk = json!({
        "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [], "usage": {"prompt_tokens": 5}
    });
    assert_round_trip::<chat::Chunk>(chunk.clone());
    let parsed: chat::Chunk = parse(chunk);
    let usage = parsed.usage.value().unwrap();
    assert_eq!(usage.prompt_tokens, Some(5));
    assert_eq!(usage.completion_tokens, None);
    assert_eq!(usage.total_tokens, None);

    assert_round_trip::<embeddings::Response>(json!({
        "object": "list", "model": "m",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.5]}],
        "usage": {"prompt_tokens": 3}
    }));
    assert_round_trip::<responses::Response>(json!({
        "id": "r", "model": "m", "output": [], "usage": {"input_tokens": 2}
    }));
    let zero: chat::Usage =
        parse(json!({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}));
    assert_eq!(zero.total_tokens, Some(0));
}

#[test]
fn explicit_nulls_round_trip_on_response_fields() {
    assert_round_trip::<chat::Chunk>(json!({
        "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "system_fingerprint": null, "service_tier": null, "usage": null,
        "choices": [{"index": 0,
            "delta": {"role": "assistant", "content": null, "refusal": null},
            "finish_reason": null, "logprobs": null}]
    }));
    assert_round_trip::<chat::Response>(json!({
        "id": "c", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0,
            "message": {"role": "assistant", "content": null, "refusal": null,
                "tool_calls": [{"id": "call_1", "type": "function",
                    "function": {"name": "f", "arguments": "{}"}}]},
            "finish_reason": "tool_calls", "logprobs": null}],
        "service_tier": null
    }));
    assert_round_trip::<completions::Response>(json!({
        "id": "cmpl-1", "object": "text_completion", "created": 1, "model": "m",
        "choices": [{"text": "hi", "index": 0, "logprobs": null, "finish_reason": null}],
        "system_fingerprint": null
    }));
    assert_round_trip::<responses::Response>(json!({
        "id": "r", "model": "m", "output": [], "error": null, "incomplete_details": null
    }));
    assert_round_trip::<chat::Response>(json!({
        "id": "c", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [], "usage": null
    }));
    assert_round_trip::<responses::Response>(json!({
        "id": "r", "model": "m", "output": [], "usage": null
    }));
    let request: chat::Request = parse(json!({
        "model": "m",
        "messages": [{"role": "assistant", "content": null,
            "tool_calls": [{"id": "call_1", "type": "function",
                "function": {"name": "f", "arguments": "{}"}}]}]
    }));
    assert_eq!(
        serde_json::to_value(&request).unwrap()["messages"][0]["content"],
        Value::Null
    );
    assert!(request.messages[0].parsed_content().unwrap().is_none());
}

#[test]
fn absent_response_fields_are_not_invented_as_null() {
    assert_round_trip::<chat::Chunk>(json!({
        "choices": [{"index": 0, "delta": {"content": "x"}}]
    }));
}

#[test]
fn responses_easy_message_reserializes_without_type() {
    let wire = json!({"model": "m", "input": [{"role": "user", "content": "hi"}]});
    let request: responses::Request = parse(wire.clone());
    assert_eq!(serde_json::to_value(&request).unwrap(), wire);
}

#[test]
fn responses_items_keep_large_payloads_raw() {
    let big = "y".repeat(1024 * 1024);
    let wire = format!(
        r#"{{"model":"m","input":[{{"role":"user","content":[{{"type":"input_text","text":"éé{big}"}}]}},{{"type":"function_call_output","call_id":"c1","output":"{big}"}},{{"type":"reasoning","id":"rs","summary":[{{"type":"summary_text","text":"s"}}],"content":[{{"type":"reasoning_text","text":"t"}}]}},{{"type":"web_search_call","id":"ws","status":"completed"}}]}}"#
    );
    let request: responses::Request = serde_json::from_str(&wire).unwrap();
    let Some(responses::Input::Items(items)) = &request.input else {
        panic!("items");
    };
    let responses::InputItem::Message(message) = &items[0] else {
        panic!("message");
    };
    assert!(message.content.as_deref().unwrap().get().len() > 1024 * 1024);
    let responses::InputItem::FunctionCallOutput(output) = &items[1] else {
        panic!("output");
    };
    assert_eq!(output.output.get(), format!("\"{big}\""));
    let responses::InputItem::Other(other) = &items[3] else {
        panic!("other");
    };
    assert_eq!(
        other.get(),
        r#"{"type":"web_search_call","id":"ws","status":"completed"}"#
    );
    assert_eq!(serde_json::to_string(&request).unwrap(), wire);
    let again: responses::Request =
        serde_json::from_value(serde_json::to_value(&request).unwrap()).unwrap();
    assert!(matches!(again.input, Some(responses::Input::Items(ref v)) if v.len() == 4));
}

#[test]
fn chat_unknown_content_part_is_kept_verbatim() {
    let content = json!([
        {"type": "text", "text": "describe"},
        {"type": "input_video", "video": {"id": "v1"}, "detail": "low"}
    ]);
    let request: chat::Request = parse(json!({
        "model": "m",
        "messages": [{"role": "user", "content": content.clone()}]
    }));
    let Some(chat::Content::Parts(parts)) = request.messages[0].parsed_content().unwrap() else {
        panic!("parts");
    };
    assert!(matches!(parts[0], chat::ContentPart::Text { ref text, .. } if text == "describe"));
    let chat::ContentPart::Other(ref other) = parts[1] else {
        panic!("unknown part falls back to Other");
    };
    assert_eq!(other, &content[1]);
    assert_eq!(serde_json::to_value(&parts).unwrap(), content);
}
