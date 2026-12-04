use bytes::Bytes;
use litellm_app::guardrails::view::{
    ChunkText, GuardrailProtocolUnsupported, GuardrailView, require_view, view_for,
};
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, OnOversize, OversizeOutcome, Role, ScanScope, TextPath, TextRef,
    ToolCall, apply_oversize,
};
use litellm_domain::guardrails::verdict::{AppliedEdits, EditError, MAX_EDITED_TEXT_BYTES};
use litellm_domain::ids::ModelGroupId;
use litellm_ports::provider::Protocol;
use serde_json::{Value, json};
use ulid::Ulid;

fn view(protocol: Protocol) -> Box<dyn GuardrailView> {
    view_for(protocol).unwrap()
}

fn extract(protocol: Protocol, body: &Value, dir: Direction, scope: &ScanScope) -> GuardrailInput {
    view(protocol).extract(body, dir, scope, ModelGroupId::new(Ulid::from_parts(1, 1)))
}

fn request(protocol: Protocol, body: &Value) -> GuardrailInput {
    extract(protocol, body, Direction::Request, &ScanScope::default())
}

fn values(input: &GuardrailInput) -> Vec<&str> {
    input.texts.iter().map(|t| t.text.as_str()).collect()
}

fn pair<'a>(input: &'a GuardrailInput, path: &str) -> Option<&'a str> {
    input
        .texts
        .iter()
        .find(|t| t.path.as_str() == path)
        .map(|t| t.text.as_str())
}

fn chat_conversation() -> Value {
    json!({
        "model": "gpt",
        "messages": [
            {"role": "system", "content": "S: be brief"},
            {"role": "user", "content": [
                {"type": "text", "text": "U1a"},
                {"type": "text", "text": "U1b"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJDRA==", "detail": "low"}}
            ]},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {
                    "name": "search",
                    "arguments": "{\"filters\":{\"tags\":[\"alpha\",\"sk-abc123\"]},\"limit\":3}"
                }},
                {"id": "call_2", "type": "function", "function": {
                    "name": "odd",
                    "arguments": "{\"a#b/c~d\":[\"hid\"]}"
                }}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "T1 result"},
            {"role": "user", "content": "U2"}
        ],
        "tools": [{"type": "function", "function": {
            "name": "search", "description": "find things", "parameters": {"type": "object"}
        }}]
    })
}

#[test]
fn tool_arguments_and_nested_content_are_inspected() {
    let input = request(Protocol::Chat, &chat_conversation());

    assert_eq!(pair(&input, "/messages/1/content/0/text"), Some("U1a"));
    assert_eq!(pair(&input, "/messages/1/content/1/text"), Some("U1b"));
    let args = "/messages/2/tool_calls/0/function/arguments";
    assert_eq!(
        pair(&input, &format!("{args}#/filters/tags/0")),
        Some("alpha")
    );
    assert_eq!(
        pair(&input, &format!("{args}#/filters/tags/1")),
        Some("sk-abc123")
    );
    assert_eq!(
        pair(
            &input,
            "/messages/2/tool_calls/1/function/arguments#/a~2b~1c~0d/0"
        ),
        Some("hid")
    );
    assert_eq!(
        input.tool_calls[0],
        ToolCall {
            id: Some("call_1".to_owned()),
            name: "search".to_owned(),
            arguments: json!({"filters": {"tags": ["alpha", "sk-abc123"]}, "limit": 3}),
            kind: Some("function".to_owned()),
            server: None,
            path: TextPath::new("/messages/2/tool_calls/0".to_owned()),
        }
    );
    assert_eq!(input.tools.len(), 1);
    assert_eq!(input.tools[0].name, "search");
    assert_eq!(input.tools[0].description.as_deref(), Some("find things"));
}

#[test]
fn unparsable_tool_arguments_are_inspected_as_one_text() {
    let body = json!({"messages": [{"role": "assistant", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{not json, token=sk-123"}}
    ]}]});
    let input = request(Protocol::Chat, &body);
    assert_eq!(
        pair(&input, "/messages/0/tool_calls/0/function/arguments"),
        Some("{not json, token=sk-123")
    );
}

#[test]
fn nested_tool_payloads_are_inspected_on_every_protocol() {
    let messages = json!({"messages": [{"role": "assistant", "content": [
        {"type": "tool_use", "id": "t", "name": "calc", "input": {"opts": {"note": ["deep-a"]}}}
    ]}]});
    let input = request(Protocol::Messages, &messages);
    assert_eq!(
        pair(&input, "/messages/0/content/0/input/opts/note/0"),
        Some("deep-a")
    );

    let responses = json!({"input": [
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{\"a\":{\"b\":\"deep-b\"}}"}
    ]});
    let input = request(Protocol::Responses, &responses);
    assert_eq!(pair(&input, "/input/0/arguments#/a/b"), Some("deep-b"));

    let gemini = json!({"contents": [{"role": "model", "parts": [
        {"functionCall": {"name": "fn", "args": {"q": {"r": "deep-c"}}}}
    ]}, {"role": "user", "parts": [
        {"functionResponse": {"name": "fn", "response": {"result": ["deep-d"]}}}
    ]}]});
    let input = request(Protocol::GenerateContent, &gemini);
    assert_eq!(
        pair(&input, "/contents/0/parts/0/functionCall/args/q/r"),
        Some("deep-c")
    );
    assert_eq!(
        pair(
            &input,
            "/contents/1/parts/0/functionResponse/response/result/0"
        ),
        Some("deep-d")
    );
}

#[test]
fn scan_scope_flags_filter_roles_and_new_messages_only() {
    let body = chat_conversation();
    let with = |f: fn(&mut ScanScope)| {
        let mut scope = ScanScope::default();
        f(&mut scope);
        values(&extract(Protocol::Chat, &body, Direction::Request, &scope))
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };

    assert_eq!(
        with(|_| {}),
        [
            "S: be brief",
            "U1a",
            "U1b",
            "alpha",
            "sk-abc123",
            "hid",
            "T1 result",
            "U2"
        ]
    );
    assert_eq!(with(|s| s.latest_role_message_only = true), ["U2"]);
    assert_eq!(
        with(|s| s.only_scan_new_messages = true),
        ["T1 result", "U2"]
    );
    assert_eq!(
        with(|s| s.skip_system_message = true),
        ["U1a", "U1b", "alpha", "sk-abc123", "hid", "T1 result", "U2"]
    );
    assert_eq!(
        with(|s| s.skip_tool_message = true),
        [
            "S: be brief",
            "U1a",
            "U1b",
            "alpha",
            "sk-abc123",
            "hid",
            "U2"
        ]
    );
    assert_eq!(with(|s| s.scan_only_tool_results = true), ["T1 result"]);
    assert!(
        with(|s| {
            s.scan_only_tool_results = true;
            s.skip_tool_message = true;
        })
        .is_empty()
    );
}

#[test]
fn scan_scope_keeps_every_block_of_the_latest_anthropic_message() {
    let body = json!({"messages": [
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "n", "input": {"k": "v"}}]},
        {"role": "user", "content": [
            {"type": "text", "text": "new question"},
            {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "tool says"}]}
        ]}
    ]});
    let run = |f: fn(&mut ScanScope)| {
        let mut scope = ScanScope::default();
        f(&mut scope);
        extract(Protocol::Messages, &body, Direction::Request, &scope)
    };
    let latest = run(|s| s.latest_role_message_only = true);
    assert_eq!(values(&latest), ["new question", "tool says"]);
    let new_only = run(|s| s.only_scan_new_messages = true);
    assert_eq!(values(&new_only), ["new question", "tool says"]);
    let tool_only = run(|s| s.scan_only_tool_results = true);
    assert_eq!(values(&tool_only), ["tool says"]);
    let no_tool = run(|s| s.skip_tool_message = true);
    assert_eq!(values(&no_tool), ["old question", "v", "new question"]);
}

#[test]
fn scan_scope_never_narrows_a_response() {
    let body = json!({"choices": [
        {"index": 0, "message": {"role": "assistant", "content": "first answer"}},
        {"index": 1, "message": {"role": "assistant", "content": "second answer"}}
    ]});
    let scope = ScanScope {
        latest_role_message_only: true,
        only_scan_new_messages: true,
        scan_only_tool_results: true,
        skip_system_message: true,
        ..ScanScope::default()
    };
    let input = extract(Protocol::Chat, &body, Direction::Response, &scope);
    assert_eq!(values(&input), ["first answer", "second answer"]);
    assert!(input.tools.is_empty());
}

#[test]
fn max_input_chars_truncates_the_extracted_texts_per_policy() {
    let input = request(Protocol::Chat, &chat_conversation());
    let scope = |policy| ScanScope {
        max_input_chars: Some(15),
        on_oversize: policy,
        ..ScanScope::default()
    };
    match apply_oversize(input.clone(), &scope(OnOversize::EvaluatePrefix)) {
        OversizeOutcome::Prefix {
            input,
            unscanned_chars,
        } => {
            assert_eq!(values(&input), ["S: be brief", "U1a", "U"]);
            assert_eq!(unscanned_chars, 30);
        }
        other => panic!("expected a prefix, got {other:?}"),
    }
    assert_eq!(
        apply_oversize(input.clone(), &scope(OnOversize::FailClosed)),
        OversizeOutcome::Refuse
    );
    assert!(matches!(
        apply_oversize(input, &scope(OnOversize::Skip)),
        OversizeOutcome::Skipped { .. }
    ));
}

fn roundtrip_cases() -> Vec<(Protocol, Value)> {
    vec![
        (Protocol::Chat, chat_conversation()),
        (
            Protocol::Messages,
            json!({
                "model": "m",
                "system": [{"type": "text", "text": "sys A"}],
                "messages": [
                    {"role": "user", "content": [
                        {"type": "text", "text": "hi"},
                        {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "res"}]}
                    ]},
                    {"role": "assistant", "content": [
                        {"type": "tool_use", "id": "t2", "name": "calc", "input": {"expr": "1+1", "opts": {"note": "deep"}}}
                    ]}
                ],
                "tools": [{"name": "calc", "description": "c", "input_schema": {"type": "object"}}]
            }),
        ),
        (
            Protocol::Responses,
            json!({
                "instructions": "be nice",
                "input": [
                    {"type": "message", "role": "user", "content": [
                        {"type": "input_text", "text": "q1"},
                        {"type": "input_image", "image_url": "https://example.invalid/y.png"}
                    ]},
                    {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{\"a\":{\"b\":\"deep\"}}"},
                    {"type": "function_call_output", "call_id": "c1", "output": "out text"}
                ]
            }),
        ),
        (
            Protocol::TextCompletion,
            json!({"model": "m", "prompt": ["p1", "p2"]}),
        ),
        (
            Protocol::GenerateContent,
            json!({
                "systemInstruction": {"parts": [{"text": "gs"}]},
                "contents": [
                    {"role": "user", "parts": [{"text": "g1"}, {"inlineData": {"mimeType": "image/png", "data": "QUJD"}}]},
                    {"role": "model", "parts": [{"functionCall": {"name": "fn", "args": {"q": "deep"}}}]},
                    {"role": "user", "parts": [{"functionResponse": {"name": "fn", "response": {"result": "fr"}}}]}
                ]
            }),
        ),
        (
            Protocol::GenerateContent,
            json!({
                "system_instruction": {"parts": [{"text": "gs"}]},
                "contents": [
                    {"parts": [{"text": "g1"}, {"inline_data": {"mime_type": "image/jpeg", "data": "QUJD"}}]}
                ]
            }),
        ),
        (
            Protocol::Embeddings,
            json!({"model": "e", "input": ["e1", "e2"]}),
        ),
    ]
}

#[test]
fn apply_roundtrips_every_text_position_for_each_protocol() {
    let scope = ScanScope {
        inspect_embeddings: true,
        ..ScanScope::default()
    };
    for (protocol, body) in roundtrip_cases() {
        let view = view(protocol);
        let model = ModelGroupId::new(Ulid::from_parts(1, 1));
        let original = view.extract(&body, Direction::Request, &scope, model);
        assert!(!original.texts.is_empty(), "{protocol:?} extracted nothing");

        let edited_texts: Vec<TextRef> = original
            .texts
            .iter()
            .enumerate()
            .map(|(i, t)| TextRef {
                path: t.path.clone(),
                text: format!("EDITED-{i}"),
            })
            .collect();
        let mut edited = body.clone();
        view.apply(
            &mut edited,
            &AppliedEdits {
                texts: edited_texts.clone(),
                dropped: Vec::new(),
            },
        )
        .unwrap();
        assert_ne!(edited, body, "{protocol:?} body did not change");
        let after = view.extract(&edited, Direction::Request, &scope, model);
        assert_eq!(after.texts, edited_texts, "{protocol:?} positions drifted");

        let mut restored = edited;
        view.apply(
            &mut restored,
            &AppliedEdits {
                texts: original.texts.clone(),
                dropped: Vec::new(),
            },
        )
        .unwrap();
        assert_eq!(
            restored, body,
            "{protocol:?} wrote outside the extracted positions"
        );
    }
}

#[test]
fn apply_rejects_stale_positions() {
    let view = view(Protocol::Chat);
    let body = chat_conversation();
    let edit = |path: &str| AppliedEdits {
        texts: vec![TextRef {
            path: TextPath::new(path),
            text: "x".to_owned(),
        }],
        dropped: Vec::new(),
    };
    for stale in [
        "/messages/9/content",
        "/messages/0",
        "/messages/2/tool_calls/0/function/arguments#/nope",
        "/messages/2/tool_calls/0/function/arguments#/limit",
        "/messages/1/content/2/image_url",
    ] {
        let mut target = body.clone();
        assert_eq!(
            view.apply(&mut target, &edit(stale)),
            Err(EditError::UnknownPosition(TextPath::new(stale))),
            "{stale}"
        );
        assert_eq!(target, body);
    }

    let mut target = body.clone();
    let mixed = AppliedEdits {
        texts: vec![
            TextRef {
                path: TextPath::new("/messages/4/content"),
                text: "changed".to_owned(),
            },
            TextRef {
                path: TextPath::new("/messages/77/content"),
                text: "changed".to_owned(),
            },
        ],
        dropped: Vec::new(),
    };
    assert!(view.apply(&mut target, &mixed).is_err());
    assert_eq!(
        target, body,
        "a failed apply must not leave a partial write"
    );
}

#[test]
fn images_expose_metadata_never_bytes() {
    let chat = request(Protocol::Chat, &chat_conversation());
    assert_eq!(chat.images.len(), 1);
    assert_eq!(chat.images[0].path.as_str(), "/messages/1/content/2");
    assert_eq!(chat.images[0].media_type.as_deref(), Some("image/png"));
    assert_eq!(chat.images[0].size_bytes, Some(4));
    assert!(!format!("{chat:?}").contains("QUJDRA"));

    let messages = json!({"messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJDRA=="}},
        {"type": "image", "source": {"type": "url", "url": "https://example.invalid/a.png"}}
    ]}]});
    let input = request(Protocol::Messages, &messages);
    assert_eq!(input.images.len(), 2);
    assert_eq!(input.images[0].media_type.as_deref(), Some("image/jpeg"));
    assert_eq!(input.images[0].size_bytes, Some(4));
    assert_eq!(input.images[1].media_type, None);
    assert_eq!(input.images[1].size_bytes, None);
    assert!(!format!("{input:?}").contains("QUJDRA"));

    let gemini = json!({"contents": [{"role": "user", "parts": [
        {"inlineData": {"mimeType": "application/pdf", "data": "QUJD"}}
    ]}]});
    let input = request(Protocol::GenerateContent, &gemini);
    assert_eq!(
        input.images[0].media_type.as_deref(),
        Some("application/pdf")
    );
    assert_eq!(input.images[0].size_bytes, Some(3));
    assert!(input.texts.is_empty());
}

#[test]
fn inline_images_carry_their_bytes_and_everything_else_carries_none() {
    let chat = request(Protocol::Chat, &chat_conversation());
    let inline = chat.images[0]
        .content
        .as_ref()
        .expect("a base64 data URL is inline");
    assert_eq!(inline.data_url(), "data:image/png;base64,QUJDRA==");

    let messages = json!({"messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJDRA=="}},
        {"type": "image", "source": {"type": "url", "url": "https://example.invalid/a.png"}}
    ]}]});
    let input = request(Protocol::Messages, &messages);
    assert_eq!(
        input.images[0]
            .content
            .as_ref()
            .map(|image| (image.media_type(), image.base64())),
        Some(("image/jpeg", "QUJDRA=="))
    );
    assert!(
        input.images[1].content.is_none(),
        "a URL is not bytes the gateway holds"
    );

    let gemini = json!({"contents": [{"role": "user", "parts": [
        {"inlineData": {"mimeType": "image/png", "data": "QUJD"}},
        {"inlineData": {"mimeType": "application/pdf", "data": "QUJD"}},
        {"fileData": {"mimeType": "image/png", "fileUri": "gs://bucket/a.png"}}
    ]}]});
    let input = request(Protocol::GenerateContent, &gemini);
    assert!(input.images[0].content.is_some());
    assert!(
        input.images[1].content.is_none(),
        "a document is not an image"
    );
    assert!(
        input.images[2].content.is_none(),
        "a file reference is not bytes"
    );

    let remote = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}},
        {"type": "image_url", "image_url": {"url": "data:image/png,%89PNG"}}
    ]}]});
    let input = request(Protocol::Chat, &remote);
    assert!(input.images.iter().all(|image| image.content.is_none()));
}

#[test]
fn embeddings_input_is_extracted_only_when_enabled() {
    let body = json!({"model": "e", "input": ["e1", "e2"]});
    let off = request(Protocol::Embeddings, &body);
    assert!(off.texts.is_empty());
    assert_eq!(off.structured_messages, None);

    let scope = ScanScope {
        inspect_embeddings: true,
        ..ScanScope::default()
    };
    let on = extract(Protocol::Embeddings, &body, Direction::Request, &scope);
    assert_eq!(values(&on), ["e1", "e2"]);
    let response = extract(
        Protocol::Embeddings,
        &json!({"data": []}),
        Direction::Response,
        &scope,
    );
    assert!(response.texts.is_empty());
}

#[test]
fn gemini_snake_case_fields_are_inspected_like_camel_case() {
    let body = json!({
        "system_instruction": {"parts": [{"text": "snake system"}]},
        "contents": [{"role": "user", "parts": [{"function_call": {"name": "f", "args": {"k": "snake arg"}}}]}]
    });
    let input = request(Protocol::GenerateContent, &body);
    assert_eq!(values(&input), ["snake system", "snake arg"]);
    let structured = input.structured_messages.unwrap();
    assert_eq!(structured[0].role, Role::System);
    assert_eq!(input.tool_calls[0].name, "f");
}

#[test]
fn response_bodies_are_extracted_for_every_protocol() {
    let completion = extract(
        Protocol::TextCompletion,
        &json!({"choices": [{"index": 0, "text": "completed text"}]}),
        Direction::Response,
        &ScanScope::default(),
    );
    assert_eq!(pair(&completion, "/choices/0/text"), Some("completed text"));

    let messages = extract(
        Protocol::Messages,
        &json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "private"},
            {"type": "text", "text": "answer"},
            {"type": "tool_use", "id": "t", "name": "n", "input": {"x": "y"}}
        ]}),
        Direction::Response,
        &ScanScope::default(),
    );
    assert_eq!(values(&messages), ["answer", "y"]);

    let responses = extract(
        Protocol::Responses,
        &json!({"output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "out"}]}
        ]}),
        Direction::Response,
        &ScanScope::default(),
    );
    assert_eq!(pair(&responses, "/output/1/content/0/text"), Some("out"));

    let gemini = extract(
        Protocol::GenerateContent,
        &json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "cand"}]}}]}),
        Direction::Response,
        &ScanScope::default(),
    );
    assert_eq!(
        pair(&gemini, "/candidates/0/content/parts/0/text"),
        Some("cand")
    );
}

fn sse(data: &str) -> Bytes {
    Bytes::from(format!("data: {data}\n\n"))
}

fn event(name: &str, data: &str) -> Bytes {
    Bytes::from(format!("event: {name}\ndata: {data}\n\n"))
}

fn chunk(protocol: Protocol, frame: &Bytes) -> Option<ChunkText> {
    view(protocol).chunk_text(frame)
}

fn text(delta: &str, index: u32, finished: bool) -> Option<ChunkText> {
    Some(ChunkText {
        delta: delta.to_owned(),
        index,
        finished,
    })
}

#[test]
fn chunk_text_extracts_deltas_for_chat_messages_responses() {
    let chat = |delta: &str, finish: &str| {
        sse(&format!(
            r#"{{"id":"c1","choices":[{{"index":0,"delta":{delta},"finish_reason":{finish}}}]}}"#
        ))
    };
    assert_eq!(
        chunk(Protocol::Chat, &chat(r#"{"content":"Hel"}"#, "null")),
        text("Hel", 0, false)
    );
    assert_eq!(
        chunk(Protocol::Chat, &chat("{}", r#""stop""#)),
        text("", 0, true)
    );
    assert_eq!(chunk(Protocol::Chat, &sse("[DONE]")), None);
    let tool_delta = chat(
        r#"{"tool_calls":[{"index":0,"function":{"arguments":"{\"a"}}]}"#,
        "null",
    );
    assert_eq!(chunk(Protocol::Chat, &tool_delta), None);
    assert_eq!(
        chunk(
            Protocol::Chat,
            &sse(r#"{"choices":[],"usage":{"total_tokens":3}}"#)
        ),
        None
    );
    let two = sse(
        r#"{"choices":[{"index":0,"delta":{"content":"a"}},{"index":1,"delta":{"content":"b"}}]}"#,
    );
    assert_eq!(chunk(Protocol::Chat, &two), text("ab", 0, false));

    let delta = event(
        "content_block_delta",
        r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hi"}}"#,
    );
    assert_eq!(chunk(Protocol::Messages, &delta), text("Hi", 1, false));
    let start = event(
        "message_start",
        r#"{"type":"message_start","message":{"id":"m"}}"#,
    );
    assert_eq!(chunk(Protocol::Messages, &start), None);
    let json_delta = event(
        "content_block_delta",
        r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{"}}"#,
    );
    assert_eq!(chunk(Protocol::Messages, &json_delta), None);
    let stop = event(
        "message_delta",
        r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"}}"#,
    );
    assert_eq!(chunk(Protocol::Messages, &stop), text("", 0, true));
    let end = event("message_stop", r#"{"type":"message_stop"}"#);
    assert_eq!(chunk(Protocol::Messages, &end), text("", 0, true));

    let resp = event(
        "response.output_text.delta",
        r#"{"type":"response.output_text.delta","item_id":"i","output_index":2,"delta":"Yo"}"#,
    );
    assert_eq!(chunk(Protocol::Responses, &resp), text("Yo", 2, false));
    let done = event(
        "response.completed",
        r#"{"type":"response.completed","response":{}}"#,
    );
    assert_eq!(chunk(Protocol::Responses, &done), text("", 0, true));
    let created = event(
        "response.created",
        r#"{"type":"response.created","response":{}}"#,
    );
    assert_eq!(chunk(Protocol::Responses, &created), None);

    let completion = sse(r#"{"choices":[{"text":"ab","index":0,"finish_reason":null}]}"#);
    assert_eq!(
        chunk(Protocol::TextCompletion, &completion),
        text("ab", 0, false)
    );
    let gemini =
        sse(r#"{"candidates":[{"content":{"parts":[{"text":"gm"}],"role":"model"},"index":0}]}"#);
    assert_eq!(
        chunk(Protocol::GenerateContent, &gemini),
        text("gm", 0, false)
    );
    let gemini_end =
        sse(r#"{"candidates":[{"content":{"parts":[{"text":"z"}]},"finishReason":"STOP"}]}"#);
    assert_eq!(
        chunk(Protocol::GenerateContent, &gemini_end),
        text("z", 0, true)
    );
    assert_eq!(chunk(Protocol::Embeddings, &sse(r#"{"data":[]}"#)), None);
}

fn payload(frame: &Bytes) -> Value {
    let text = std::str::from_utf8(frame).unwrap();
    let line = text.lines().find_map(|l| l.strip_prefix("data: ")).unwrap();
    serde_json::from_str(line).unwrap()
}

#[test]
fn rewrite_chunk_preserves_non_text_fields() {
    let original = json!({
        "id": "c1", "object": "chat.completion.chunk", "created": 7, "model": "m",
        "system_fingerprint": "fp", "usage": null,
        "choices": [{"index": 0, "logprobs": null, "delta": {"role": "assistant", "content": "secret"}, "finish_reason": null}]
    });
    let frame = sse(&original.to_string());
    let rewritten = view(Protocol::Chat)
        .rewrite_chunk(&frame, "[MASKED]")
        .unwrap();
    let mut expected = original.clone();
    expected["choices"][0]["delta"]["content"] = json!("[MASKED]");
    assert_eq!(payload(&rewritten), expected);
    assert!(rewritten.starts_with(b"data: "));
    assert!(rewritten.ends_with(b"\n\n"));

    let crlf = Bytes::from(format!("data: {original}\r\n\r\n"));
    let rewritten = view(Protocol::Chat).rewrite_chunk(&crlf, "x").unwrap();
    assert!(rewritten.ends_with(b"\r\n\r\n"));
    assert_eq!(chunk(Protocol::Chat, &rewritten), text("x", 0, false));

    let messages = event(
        "content_block_delta",
        r#"{"type":"content_block_delta","index":3,"delta":{"type":"text_delta","text":"secret"}}"#,
    );
    let rewritten = view(Protocol::Messages)
        .rewrite_chunk(&messages, "ok")
        .unwrap();
    assert!(rewritten.starts_with(b"event: content_block_delta\ndata: "));
    assert_eq!(
        payload(&rewritten),
        json!({"type": "content_block_delta", "index": 3, "delta": {"type": "text_delta", "text": "ok"}})
    );

    let responses = event(
        "response.output_text.delta",
        r#"{"type":"response.output_text.delta","item_id":"i","output_index":2,"delta":"secret"}"#,
    );
    let rewritten = view(Protocol::Responses)
        .rewrite_chunk(&responses, "ok")
        .unwrap();
    assert_eq!(
        payload(&rewritten),
        json!({"type": "response.output_text.delta", "item_id": "i", "output_index": 2, "delta": "ok"})
    );

    let gemini = sse(
        r#"{"candidates":[{"content":{"parts":[{"text":"secret"}],"role":"model"},"safetyRatings":[{"category":"c"}]}],"usageMetadata":{"totalTokenCount":1}}"#,
    );
    let rewritten = view(Protocol::GenerateContent)
        .rewrite_chunk(&gemini, "ok")
        .unwrap();
    assert_eq!(
        payload(&rewritten),
        json!({"candidates": [{"content": {"parts": [{"text": "ok"}], "role": "model"}, "safetyRatings": [{"category": "c"}]}], "usageMetadata": {"totalTokenCount": 1}})
    );
}

#[test]
fn rewrite_chunk_clears_extra_choices_and_flushes_into_the_final_chunk() {
    let two = sse(
        r#"{"choices":[{"index":0,"delta":{"content":"a"}},{"index":1,"delta":{"content":"b"}}]}"#,
    );
    let rewritten = view(Protocol::Chat).rewrite_chunk(&two, "AB").unwrap();
    assert_eq!(
        payload(&rewritten),
        json!({"choices": [{"index": 0, "delta": {"content": "AB"}}, {"index": 1, "delta": {"content": ""}}]})
    );

    let last = sse(r#"{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#);
    let rewritten = view(Protocol::Chat).rewrite_chunk(&last, "tail").unwrap();
    assert_eq!(chunk(Protocol::Chat, &rewritten), text("tail", 0, true));
    assert_eq!(
        payload(&rewritten)["choices"][0]["finish_reason"],
        json!("stop")
    );
}

#[test]
fn rewrite_chunk_refuses_chunks_it_cannot_hold_text() {
    let stop = event("message_stop", r#"{"type":"message_stop"}"#);
    assert!(matches!(
        view(Protocol::Messages).rewrite_chunk(&stop, "tail"),
        Err(EditError::UnknownPosition(_))
    ));
    assert!(
        view(Protocol::Chat)
            .rewrite_chunk(&sse("[DONE]"), "x")
            .is_err()
    );
    let frame = sse(r#"{"choices":[{"index":0,"delta":{"content":"a"}}]}"#);
    let huge = "x".repeat(MAX_EDITED_TEXT_BYTES + 1);
    assert!(matches!(
        view(Protocol::Chat).rewrite_chunk(&frame, &huge),
        Err(EditError::TooLong { .. })
    ));
}

#[test]
fn unsupported_protocol_is_400_not_skipped() {
    for protocol in [Protocol::Interactions, Protocol::A2a] {
        assert!(view_for(protocol).is_none());
        let refused = require_view(protocol).err();
        assert_eq!(refused, Some(GuardrailProtocolUnsupported(protocol)));
    }
    assert_eq!(GuardrailProtocolUnsupported::STATUS, 400);
    assert_eq!(
        GuardrailProtocolUnsupported::CODE,
        "guardrail_protocol_unsupported"
    );
    for protocol in [
        Protocol::Chat,
        Protocol::Messages,
        Protocol::Responses,
        Protocol::TextCompletion,
        Protocol::GenerateContent,
        Protocol::Embeddings,
    ] {
        assert!(require_view(protocol).is_ok(), "{protocol:?}");
    }
}

#[test]
fn unicode_and_base64_inputs_are_passed_through_unmodified_for_drivers() {
    let homoglyphs = "ｓｋ－ＡＢＣ１２３ zero\u{200b}width \u{202e}evil";
    let encoded = "c2stYWJjMTIz";
    let body = json!({"messages": [
        {"role": "user", "content": homoglyphs},
        {"role": "user", "content": [{"type": "text", "text": encoded}]}
    ]});
    let input = request(Protocol::Chat, &body);
    assert_eq!(values(&input), [homoglyphs, encoded]);
    let structured = input.structured_messages.unwrap();
    assert_eq!(structured[0].text, homoglyphs);
    assert_eq!(structured[1].text, encoded);
}

fn attachment_kinds(protocol: Protocol, body: &Value) -> Vec<(String, String)> {
    request(protocol, body)
        .unscannable
        .iter()
        .map(|a| (a.path.as_str().to_owned(), a.kind.clone()))
        .collect()
}

#[test]
fn non_image_attachments_are_listed_for_the_runner_not_dropped() {
    let chat = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "listen"},
        {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}},
        {"type": "file", "file": {"file_id": "file-1"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJDRA=="}}
    ]}]});
    assert_eq!(
        attachment_kinds(Protocol::Chat, &chat),
        vec![
            ("/messages/0/content/1".to_owned(), "input_audio".to_owned()),
            ("/messages/0/content/2".to_owned(), "file".to_owned()),
        ]
    );
    let responses = json!({"input": [{"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "read"},
        {"type": "input_file", "file_id": "file-2"}
    ]}]});
    assert_eq!(
        attachment_kinds(Protocol::Responses, &responses),
        vec![("/input/0/content/1".to_owned(), "input_file".to_owned())]
    );
    let messages = json!({"messages": [{"role": "user", "content": [
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "QUJD"}},
        {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "plain"}}
    ]}]});
    assert_eq!(
        attachment_kinds(Protocol::Messages, &messages),
        vec![("/messages/0/content/0".to_owned(), "document".to_owned())],
        "a text document is scanned as text, a binary one is listed"
    );
}

#[test]
fn attachments_outside_the_scan_scope_are_not_listed() {
    let body = json!({"messages": [
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}}]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "now text only"}
    ]});
    let scope = ScanScope {
        latest_role_message_only: true,
        ..ScanScope::default()
    };
    let input = extract(Protocol::Chat, &body, Direction::Request, &scope);
    assert!(input.unscannable.is_empty());
}

#[test]
fn unknown_part_types_are_listed_as_unscannable_for_every_protocol() {
    let chat = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"},
        {"type": "hologram", "payload": "x"},
        {"payload": "no type and no text"}
    ]}]});
    assert_eq!(
        attachment_kinds(Protocol::Chat, &chat),
        vec![
            ("/messages/0/content/1".to_owned(), "hologram".to_owned()),
            ("/messages/0/content/2".to_owned(), "unknown".to_owned()),
        ]
    );
    let responses = json!({"input": [{"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "hi"},
        {"type": "future_part", "blob": 1}
    ]}]});
    assert_eq!(
        attachment_kinds(Protocol::Responses, &responses),
        vec![("/input/0/content/1".to_owned(), "future_part".to_owned())]
    );
    let messages = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"},
        {"type": "search_result", "content": []},
        {"type": "thinking", "thinking": "..."}
    ]}]});
    assert_eq!(
        attachment_kinds(Protocol::Messages, &messages),
        vec![(
            "/messages/0/content/1".to_owned(),
            "search_result".to_owned()
        )]
    );
}

#[test]
fn a_text_document_source_is_scanned_as_text() {
    let body = json!({"messages": [{"role": "user", "content": [
        {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "plain body"}}
    ]}]});
    let input = request(Protocol::Messages, &body);
    assert_eq!(values(&input), ["plain body"]);
    assert!(input.unscannable.is_empty());
}

fn path(text: &str) -> TextPath {
    TextPath::new(text.to_owned())
}

fn dropping(paths: &[&str]) -> AppliedEdits {
    AppliedEdits {
        texts: Vec::new(),
        dropped: paths.iter().map(|p| path(p)).collect(),
    }
}

fn many_calls() -> Value {
    json!({"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": (0..5)
            .map(|i| json!({"id": format!("c{i}"), "type": "function",
                            "function": {"name": format!("f{i}"), "arguments": "{}"}}))
            .collect::<Vec<_>>()},
    ]})
}

fn ids(body: &Value) -> Vec<String> {
    body["messages"][1]["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|call| call["id"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn removing_several_calls_never_shifts_the_ones_that_stay() {
    let view = view(Protocol::Chat);
    let mut body = many_calls();
    let input = request(Protocol::Chat, &body);
    let found: Vec<&str> = input.tool_calls.iter().map(|c| c.path.as_str()).collect();
    assert_eq!(
        found,
        (0..5)
            .map(|i| format!("/messages/1/tool_calls/{i}"))
            .collect::<Vec<_>>()
    );

    view.apply(
        &mut body,
        &dropping(&["/messages/1/tool_calls/1", "/messages/1/tool_calls/3"]),
    )
    .unwrap();
    assert_eq!(ids(&body), ["c0", "c2", "c4"]);

    let mut again = many_calls();
    view.apply(
        &mut again,
        &dropping(&[
            "/messages/1/tool_calls/3",
            "/messages/1/tool_calls/0",
            "/messages/1/tool_calls/4",
        ]),
    )
    .unwrap();
    assert_eq!(
        ids(&again),
        ["c1", "c2"],
        "the order the paths come in does not matter"
    );

    let mut everything = many_calls();
    let all: Vec<String> = (0..5)
        .map(|i| format!("/messages/1/tool_calls/{i}"))
        .collect();
    let all: Vec<&str> = all.iter().map(String::as_str).collect();
    view.apply(&mut everything, &dropping(&all)).unwrap();
    assert!(ids(&everything).is_empty());
}

#[test]
fn a_removal_that_cannot_be_applied_changes_nothing() {
    let view = view(Protocol::Chat);
    let original = many_calls();
    let mut body = original.clone();
    let edits = AppliedEdits {
        texts: vec![TextRef {
            path: path("/messages/0/content"),
            text: "changed".to_owned(),
        }],
        dropped: vec![
            path("/messages/1/tool_calls/1"),
            path("/messages/1/tool_calls/9"),
        ],
    };
    assert!(matches!(
        view.apply(&mut body, &edits),
        Err(EditError::UnknownPosition(p)) if p.as_str() == "/messages/1/tool_calls/9"
    ));
    assert_eq!(
        body, original,
        "neither the text edit nor the first removal stuck"
    );

    for bad in [
        "no-slash",
        "/messages/7/tool_calls/0",
        "/messages/0/content/0",
    ] {
        let mut copy = original.clone();
        assert!(view.apply(&mut copy, &dropping(&[bad])).is_err(), "{bad}");
        assert_eq!(copy, original);
    }
}

#[test]
fn a_text_edit_and_a_removal_land_together() {
    let view = view(Protocol::Chat);
    let mut body = many_calls();
    let edits = AppliedEdits {
        texts: vec![TextRef {
            path: path("/messages/0/content"),
            text: "edited".to_owned(),
        }],
        dropped: vec![path("/messages/1/tool_calls/2")],
    };
    view.apply(&mut body, &edits).unwrap();
    assert_eq!(body["messages"][0]["content"], "edited");
    assert_eq!(ids(&body), ["c0", "c1", "c3", "c4"]);
}

#[test]
fn calls_and_definitions_carry_their_kind_server_and_path_on_every_protocol() {
    let responses = json!({
        "tools": [
            {"type": "function", "name": "lookup", "parameters": {}},
            {"type": "mcp", "server_label": "github", "server_url": "https://example.test/mcp"},
            {"type": "web_search"}
        ],
        "input": [{"type": "function_call", "call_id": "c", "name": "lookup", "arguments": "{}"}]
    });
    let input = request(Protocol::Responses, &responses);
    let defs: Vec<_> = input
        .tools
        .iter()
        .map(|t| {
            (
                t.name.as_str(),
                t.kind.as_deref(),
                t.server.as_deref(),
                t.path.as_str(),
            )
        })
        .collect();
    assert_eq!(
        defs,
        vec![
            ("lookup", Some("function"), None, "/tools/0"),
            ("mcp", Some("mcp"), Some("github"), "/tools/1"),
            ("web_search", Some("web_search"), None, "/tools/2"),
        ]
    );
    assert_eq!(input.tool_calls[0].kind.as_deref(), Some("function"));
    assert_eq!(input.tool_calls[0].path.as_str(), "/input/0");

    let messages = json!({
        "tools": [
            {"name": "calc", "input_schema": {}},
            {"type": "mcp_toolset", "mcp_server_name": "files"}
        ],
        "messages": [{"role": "assistant", "content": [
            {"type": "tool_use", "id": "t", "name": "calc", "input": {}},
            {"type": "mcp_tool_use", "id": "m", "name": "read", "server_name": "files", "input": {}}
        ]}]
    });
    let input = request(Protocol::Messages, &messages);
    let defs: Vec<_> = input
        .tools
        .iter()
        .map(|t| (t.kind.as_deref(), t.server.as_deref(), t.path.as_str()))
        .collect();
    assert_eq!(
        defs,
        vec![
            (Some("function"), None, "/tools/0"),
            (Some("mcp"), Some("files"), "/tools/1")
        ]
    );
    let calls: Vec<_> = input
        .tool_calls
        .iter()
        .map(|c| (c.kind.as_deref(), c.server.as_deref(), c.path.as_str()))
        .collect();
    assert_eq!(
        calls,
        vec![
            (Some("function"), None, "/messages/0/content/0"),
            (Some("mcp"), Some("files"), "/messages/0/content/1")
        ]
    );

    let gemini = json!({
        "tools": [{"functionDeclarations": [{"name": "a"}, {"name": "b"}]}],
        "contents": [{"role": "model", "parts": [{"functionCall": {"name": "a", "args": {}}}]}]
    });
    let input = request(Protocol::GenerateContent, &gemini);
    let paths: Vec<_> = input.tools.iter().map(|t| t.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            "/tools/0/functionDeclarations/0",
            "/tools/0/functionDeclarations/1"
        ]
    );
    assert_eq!(input.tool_calls[0].path.as_str(), "/contents/0/parts/0");
}

#[test]
fn removing_a_definition_or_a_legacy_function_call_works_and_keeps_the_rest() {
    let view = view(Protocol::Chat);
    let mut body = json!({
        "messages": [{"role": "assistant", "function_call": {"name": "f", "arguments": "{}"}}],
        "tools": [
            {"type": "function", "function": {"name": "keep"}},
            {"type": "function", "function": {"name": "gone"}},
            {"type": "function", "function": {"name": "keep2"}}
        ]
    });
    let input = request(Protocol::Chat, &body);
    assert_eq!(
        input.tool_calls[0].path.as_str(),
        "/messages/0/function_call"
    );
    view.apply(
        &mut body,
        &dropping(&["/tools/1", "/messages/0/function_call"]),
    )
    .unwrap();
    let names: Vec<&str> = body["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["keep", "keep2"]);
    assert!(body["messages"][0].get("function_call").is_none());
}

#[test]
fn mcp_locations_are_extracted_exactly_as_the_request_wrote_them() {
    let responses = json!({
        "tools": [
            {"type": "mcp", "server_label": "a", "server_url": "https://one.test/mcp"},
            {"type": "mcp", "server_label": "b", "connector_id": "connector_x"},
            {"type": "mcp", "server_label": "c", "server_url": {"nested": 1}},
            {"type": "mcp", "server_label": "d", "server_url": null}
        ]
    });
    let input = request(Protocol::Responses, &responses);
    let found: Vec<_> = input
        .tools
        .iter()
        .map(|t| (t.url.as_deref(), t.connector_id.as_deref()))
        .collect();
    assert_eq!(
        found,
        vec![
            (Some("https://one.test/mcp"), None),
            (None, Some("connector_x")),
            (Some("{\"nested\":1}"), None),
            (None, None),
        ]
    );
}

#[test]
fn messages_mcp_servers_are_definitions_the_drivers_can_inspect() {
    let body = json!({
        "mcp_servers": [
            {"type": "url", "url": "https://one.test/mcp", "name": "files", "authorization_token": "t"},
            {"type": "url", "url": "https://two.test/mcp"},
            "not an object"
        ],
        "tools": [
            {"name": "calc", "input_schema": {}},
            {"type": "mcp_toolset", "mcp_server_name": "files"}
        ]
    });
    let input = request(Protocol::Messages, &body);
    let defs: Vec<_> = input
        .tools
        .iter()
        .map(|t| {
            (
                t.name.as_str(),
                t.kind.as_deref(),
                t.server.as_deref(),
                t.url.as_deref(),
                t.path.as_str(),
            )
        })
        .collect();
    assert_eq!(
        defs,
        vec![
            ("calc", Some("function"), None, None, "/tools/0"),
            ("mcp", Some("mcp"), Some("files"), None, "/tools/1"),
            (
                "mcp",
                Some("mcp"),
                Some("files"),
                Some("https://one.test/mcp"),
                "/mcp_servers/0"
            ),
            (
                "mcp",
                Some("mcp"),
                None,
                Some("https://two.test/mcp"),
                "/mcp_servers/1"
            ),
            ("mcp", Some("mcp"), None, None, "/mcp_servers/2"),
        ]
    );
}

#[test]
fn dropping_an_mcp_server_definition_removes_only_that_entry() {
    let mut body = json!({
        "mcp_servers": [{"name": "a", "url": "u0"}, {"name": "b", "url": "u1"}],
        "tools": [{"name": "calc", "input_schema": {}}]
    });
    let view = view(Protocol::Messages);
    let edits = AppliedEdits {
        texts: Vec::new(),
        dropped: vec![path("/mcp_servers/0")],
    };
    view.apply(&mut body, &edits).unwrap();
    assert_eq!(body["mcp_servers"], json!([{"name": "b", "url": "u1"}]));
    assert_eq!(body["tools"][0]["name"], "calc");
}

#[test]
fn only_function_and_custom_tools_are_named_by_the_client() {
    let responses = json!({"tools": [
        {"type": "web_search", "name": "calc"},
        {"type": "mcp", "name": "calc", "server_label": "s"},
        {"type": "function", "name": "calc"},
        {"type": "custom", "name": "grammar"},
        {"type": "function"}
    ]});
    let input = request(Protocol::Responses, &responses);
    let names: Vec<_> = input.tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["web_search", "mcp", "calc", "grammar", "function"]);

    let messages = json!({"tools": [
        {"type": "web_search_20250305", "name": "calc"},
        {"type": "custom", "name": "calc", "input_schema": {}},
        {"name": "calc", "input_schema": {}}
    ]});
    let input = request(Protocol::Messages, &messages);
    let names: Vec<_> = input.tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["web_search_20250305", "calc", "calc"]);

    let chat = json!({"tools": [
        {"type": "computer", "function": {"name": "calc", "parameters": {}}},
        {"type": "function", "function": {"name": "calc", "parameters": {}}}
    ]});
    let input = request(Protocol::Chat, &chat);
    let names: Vec<_> = input.tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["computer", "calc"]);
}

fn shapes(input: &GuardrailInput) -> Vec<(&str, Option<&str>, &str)> {
    input
        .tools
        .iter()
        .map(|t| (t.name.as_str(), t.kind.as_deref(), t.path.as_str()))
        .collect()
}

#[test]
fn a_tool_of_unexpected_shape_is_still_shown_on_every_protocol() {
    let chat = json!({
        "tools": [
            {"type": "computer_20250124"},
            {"type": "function"},
            {"function": {"parameters": {}}},
            5,
            {"type": "function", "function": {"name": "calc"}}
        ],
        "functions": [7, {"name": "legacy"}]
    });
    assert_eq!(
        shapes(&request(Protocol::Chat, &chat)),
        [
            ("computer_20250124", Some("computer_20250124"), "/tools/0"),
            ("", None, "/tools/1"),
            ("", None, "/tools/2"),
            ("", None, "/tools/3"),
            ("calc", Some("function"), "/tools/4"),
            ("", None, "/functions/0"),
            ("legacy", Some("function"), "/functions/1"),
        ]
    );

    let responses = json!({"tools": [9, {"type": "web_search"}]});
    assert_eq!(
        shapes(&request(Protocol::Responses, &responses)),
        [
            ("", None, "/tools/0"),
            ("web_search", Some("web_search"), "/tools/1")
        ]
    );

    let messages = json!({"tools": [null, {"type": "bash_20250124"}]});
    assert_eq!(
        shapes(&request(Protocol::Messages, &messages)),
        [
            ("", None, "/tools/0"),
            ("bash_20250124", Some("bash_20250124"), "/tools/1")
        ]
    );

    let gemini = json!({"tools": [
        3,
        {"functionDeclarations": [1, {"description": "x"}, {"name": "ok"}]},
        {"function_declarations": "nope"}
    ]});
    assert_eq!(
        shapes(&request(Protocol::GenerateContent, &gemini)),
        [
            ("", None, "/tools/0"),
            ("", None, "/tools/1/functionDeclarations/0"),
            ("", None, "/tools/1/functionDeclarations/1"),
            ("ok", Some("function"), "/tools/1/functionDeclarations/2"),
            ("", None, "/tools/2/function_declarations"),
        ]
    );
}

#[test]
fn a_gemini_entry_without_declarations_is_named_by_its_single_key() {
    let gemini = json!({"tools": [
        {"googleSearch": {}},
        {"codeExecution": {}},
        {"googleSearch": {}, "codeExecution": {}},
        {}
    ]});
    assert_eq!(
        shapes(&request(Protocol::GenerateContent, &gemini)),
        [
            ("googleSearch", Some("googleSearch"), "/tools/0"),
            ("codeExecution", Some("codeExecution"), "/tools/1"),
            ("", None, "/tools/2"),
            ("", None, "/tools/3"),
        ]
    );
}

#[test]
fn a_gemini_built_in_beside_declarations_is_shown_too() {
    let gemini = json!({"tools": [
        {"functionDeclarations": [{"name": "ok"}], "googleSearch": {}, "codeExecution": {}}
    ]});
    let input = request(Protocol::GenerateContent, &gemini);
    let mut shown = shapes(&input);
    shown.sort();
    assert_eq!(
        shown,
        [
            (
                "codeExecution",
                Some("codeExecution"),
                "/tools/0/codeExecution"
            ),
            (
                "googleSearch",
                Some("googleSearch"),
                "/tools/0/googleSearch"
            ),
            ("ok", Some("function"), "/tools/0/functionDeclarations/0"),
        ]
    );
}
