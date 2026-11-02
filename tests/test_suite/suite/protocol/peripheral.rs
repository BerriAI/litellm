//! generateContent payloads follow the Gemini REST reference (ai.google.dev/api/generate-content),
//! interactions the Interactions API guide and its OpenAPI-generated types in the reference repo
//! (`litellm/types/interactions/generated.py`), and A2A the 0.3 specification
//! (a2a-protocol.org/v0.3.0/specification), all read 2026-11-02.

use super::{assert_known_fields, assert_round_trip, parse};
use litellm_protocol::{a2a, generate_content, interactions};
use serde_json::json;

#[test]
fn generate_content_request_subset_keeps_extra() {
    let wire = json!({
        "contents": [{"role": "user", "parts": [
            {"text": "Tell me about this instrument"},
            {"inlineData": {"mimeType": "image/jpeg", "data": "/9j/4AAQSkZJRg=="}},
            {"fileData": {"mimeType": "application/pdf", "fileUri": "gs://cloud-samples-data/generative-ai/pdf/2403.05530.pdf"}}
        ]}],
        "systemInstruction": {"parts": [{"text": "You are a cat. Your name is Neko."}]},
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"}
        ],
        "generationConfig": {"stopSequences": ["Title"], "temperature": 1.0, "maxOutputTokens": 800,
            "topP": 0.8, "topK": 10, "responseLogprobs": true,
            "thinkingConfig": {"thinkingBudget": -1, "includeThoughts": true}},
        "tools": [{"functionDeclarations": [{"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]},
            {"googleSearch": {}}],
        "cachedContent": "cachedContents/abc123"
    });
    let request: generate_content::Request = parse(wire.clone());
    let parts = request.contents[0].parts.as_ref().unwrap();
    assert_eq!(
        parts[0].text.as_deref(),
        Some("Tell me about this instrument")
    );
    assert_eq!(
        parts[1].inline_data.as_ref().unwrap().mime_type,
        "image/jpeg"
    );
    assert!(
        parts[2]
            .file_data
            .as_ref()
            .unwrap()
            .file_uri
            .starts_with("gs://")
    );
    assert!(request.safety_settings.is_some());
    let config = request.generation_config.as_ref().unwrap();
    assert_eq!(config.top_k, Some(10));
    assert_eq!(config.extra["responseLogprobs"], true);
    assert_eq!(
        config.thinking_config.as_ref().unwrap().thinking_budget,
        Some(-1)
    );
    let tools = request.tools.as_ref().unwrap();
    assert!(tools[0].function_declarations.is_some());
    assert_eq!(tools[1].extra["googleSearch"], json!({}));
    assert_eq!(
        request.cached_content.as_deref(),
        Some("cachedContents/abc123")
    );
    assert_eq!(serde_json::to_value(&request).unwrap(), wire);
}

/// Google's own curl samples send `system_instruction`, `inline_data` and `mime_type`.
#[test]
fn generate_content_accepts_snake_case_request_keys() {
    let request: generate_content::Request = parse(json!({
        "system_instruction": {"parts": [{"text": "You are a cat. Your name is Neko."}]},
        "contents": [{"parts": [
            {"text": "Tell me about this instrument"},
            {"inline_data": {"mime_type": "image/jpeg", "data": "/9j/4AAQSkZJRg=="}}
        ]}],
        "generation_config": {"max_output_tokens": 800, "top_k": 10}
    }));
    assert!(request.system_instruction.is_some());
    let parts = request.contents[0].parts.as_ref().unwrap();
    assert_eq!(
        parts[1].inline_data.as_ref().unwrap().mime_type,
        "image/jpeg"
    );
    let config = request.generation_config.as_ref().unwrap();
    assert_eq!(
        (config.top_k, config.max_output_tokens),
        (Some(10), Some(800))
    );
    assert!(request.extra.is_empty());
}

#[test]
fn generate_content_known_fields_match_struct_fields() {
    assert_known_fields::<generate_content::Request>(
        json!({
            "contents": [{"role": "user", "parts": [{"text": "Hi"}]}],
            "systemInstruction": {"parts": [{"text": "Be brief."}]},
            "generationConfig": {"temperature": 0.5},
            "safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"}],
            "tools": [{"codeExecution": {}}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["get_weather"]}},
            "cachedContent": "cachedContents/abc123",
            "labels": {"team": "search"},
            "serviceTier": "standard",
            "store": false
        }),
        generate_content::Request::KNOWN_FIELDS,
    );
}

#[test]
fn generate_content_response_reads_parts_and_usage_metadata() {
    let wire = json!({
        "candidates": [{
            "content": {"role": "model", "parts": [
                {"text": "Let me look up the weather.", "thought": true},
                {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
                 "thoughtSignature": "CiIBVKhc7oDKhJ0ZmlsZS1zaWduYXR1cmU="},
                {"text": "It is sunny in Paris."}
            ]},
            "finishReason": "STOP",
            "index": 0,
            "safetyRatings": [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "NEGLIGIBLE"}]
        }],
        "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 18, "cachedContentTokenCount": 4,
            "thoughtsTokenCount": 30, "totalTokenCount": 60,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 12}]},
        "modelVersion": "gemini-3.8-flash",
        "responseId": "mZ2bZ5W5Kc2Uz7IP1Mj5wAs"
    });
    let response: generate_content::Response = parse(wire.clone());
    let candidate = &response.candidates.as_ref().unwrap()[0];
    assert_eq!(candidate.finish_reason.as_deref(), Some("STOP"));
    let parts = candidate.content.as_ref().unwrap().parts.as_ref().unwrap();
    assert_eq!(parts[0].thought, Some(true));
    let call = parts[1].function_call.as_ref().unwrap();
    assert_eq!(
        (call.name.as_str(), call.args.as_ref().unwrap().get()),
        ("get_weather", r#"{"city":"Paris"}"#)
    );
    assert!(parts[1].thought_signature.is_some());
    let usage = response.usage_metadata.as_ref().unwrap();
    assert_eq!(
        (
            usage.prompt_token_count,
            usage.candidates_token_count,
            usage.thoughts_token_count,
            usage.total_token_count
        ),
        (Some(12), Some(18), Some(30), Some(60))
    );
    assert_eq!(usage.cached_content_token_count, Some(4));
    assert_eq!(response.model_version.as_deref(), Some("gemini-3.8-flash"));
    assert_eq!(serde_json::to_value(&response).unwrap(), wire);
}

#[test]
fn generate_content_blocked_prompt_has_no_candidates() {
    let wire = json!({
        "promptFeedback": {"blockReason": "SAFETY",
            "safetyRatings": [{"category": "HARM_CATEGORY_HARASSMENT", "probability": "HIGH"}]},
        "usageMetadata": {"promptTokenCount": 8, "totalTokenCount": 8},
        "modelVersion": "gemini-3.8-flash"
    });
    let response: generate_content::Response = parse(wire.clone());
    assert!(response.candidates.is_none());
    assert_eq!(
        response
            .usage_metadata
            .as_ref()
            .unwrap()
            .candidates_token_count,
        None
    );
    assert_eq!(serde_json::to_value(&response).unwrap(), wire);
}

#[test]
fn interactions_request_model_and_agent_forms() {
    let follow_up = json!({
        "model": "gemini-3.8-flash",
        "input": "What is my name?",
        "previous_interaction_id": "PREVIOUS_INTERACTION_ID"
    });
    let request: interactions::Request = parse(follow_up.clone());
    assert_eq!(request.model.as_deref(), Some("gemini-3.8-flash"));
    assert!(request.agent.is_none());
    assert_eq!(
        request.previous_interaction_id.as_deref(),
        Some("PREVIOUS_INTERACTION_ID")
    );
    assert_eq!(request.input.get(), r#""What is my name?""#);
    assert_eq!(serde_json::to_value(&request).unwrap(), follow_up);

    let research = json!({
        "agent": "deep-research-preview-04-2026",
        "input": [{"role": "user", "content": [{"type": "text", "text": "Research the history of Google TPUs."}]}],
        "background": true,
        "store": true,
        "agent_config": {"type": "deep-research", "thinking_summaries": "auto"}
    });
    let request: interactions::Request = parse(research.clone());
    assert!(request.model.is_none());
    assert_eq!(
        request.agent.as_deref(),
        Some("deep-research-preview-04-2026")
    );
    assert_eq!(request.background, Some(true));
    assert_eq!(serde_json::to_value(&request).unwrap(), research);
}

#[test]
fn interactions_known_fields_match_struct_fields() {
    assert_known_fields::<interactions::Request>(
        json!({
            "model": "gemini-3.8-flash",
            "agent": "deep-research-preview-04-2026",
            "input": "Hi",
            "system_instruction": "Be brief.",
            "tools": [{"type": "function", "name": "get_weather", "description": "Weather",
                "parameters": {"type": "object"}}, {"type": "google_search"}],
            "generation_config": {"temperature": 0.5, "thinking_level": "low", "max_output_tokens": 256},
            "stream": true,
            "store": true,
            "background": false,
            "previous_interaction_id": "v1_abc",
            "response_modalities": ["TEXT"],
            "response_format": {"type": "object"},
            "response_mime_type": "application/json",
            "agent_config": {"type": "dynamic"},
            "environment": "remote"
        }),
        interactions::Request::KNOWN_FIELDS,
    );
}

#[test]
fn interactions_response_round_trips_with_usage() {
    let wire = json!({
        "id": "v1_ChdpdF9pbnRlcmFjdGlvbl9pZA",
        "object": "interaction",
        "model": "gemini-3.8-flash",
        "status": "completed",
        "created": "2026-11-02T10:00:00Z",
        "updated": "2026-11-02T10:00:02Z",
        "outputs": [{"type": "text", "text": "Your name is Phil."}],
        "usage": {"total_input_tokens": 20, "total_output_tokens": 6, "total_reasoning_tokens": 0,
            "total_tokens": 26, "input_tokens_by_modality": [{"modality": "text", "tokens": 20}]},
        "previous_interaction_id": "v1_prev"
    });
    let response: interactions::Response = parse(wire.clone());
    assert_eq!(response.status, "completed");
    let usage = response.usage.as_ref().unwrap();
    assert_eq!(
        (
            usage.total_input_tokens,
            usage.total_output_tokens,
            usage.total_cached_tokens
        ),
        (Some(20), Some(6), None)
    );
    assert_eq!(serde_json::to_value(&response).unwrap(), wire);
}

#[test]
fn a2a_parts_text_data_file() {
    let parts = json!([
        {"kind": "text", "text": "Hello, world!"},
        {"kind": "data", "data": {"city": "Paris", "days": [1, 2]}, "metadata": {"source": "form"}},
        {"kind": "file", "file": {"bytes": "iVBORw0KGgo=", "mimeType": "image/png", "name": "chart.png"}},
        {"kind": "file", "file": {"uri": "https://example.com/report.pdf", "mimeType": "application/pdf"}}
    ]);
    let parsed: Vec<a2a::Part> = parse(parts.clone());
    assert!(matches!(parsed[0], a2a::Part::Text(ref t) if t.text == "Hello, world!"));
    let a2a::Part::Data(ref data) = parsed[1] else {
        panic!("data part");
    };
    assert_eq!(data.data.get(), r#"{"city":"Paris","days":[1,2]}"#);
    assert_eq!(data.metadata, Some(json!({"source": "form"})));
    let a2a::Part::File(ref bytes) = parsed[2] else {
        panic!("file part with bytes");
    };
    assert!(
        matches!(bytes.file, a2a::File::Bytes(ref b) if b.mime_type.as_deref() == Some("image/png"))
    );
    let a2a::Part::File(ref uri) = parsed[3] else {
        panic!("file part with uri");
    };
    assert!(matches!(uri.file, a2a::File::Uri(ref u) if u.uri.ends_with("report.pdf")));
    assert_eq!(serde_json::to_value(&parsed).unwrap(), parts);
}

/// A part with no `kind`, or a kind the 0.3 spec does not define, is not guessed at.
#[test]
fn a2a_part_without_known_kind_is_kept_verbatim() {
    let parts = json!([{"text": "no kind"}, {"kind": "video", "uri": "https://example.com/v.mp4"}]);
    let parsed: Vec<a2a::Part> = parse(parts.clone());
    assert!(
        parsed
            .iter()
            .all(|part| matches!(part, a2a::Part::Other(_)))
    );
    assert_eq!(serde_json::to_value(&parsed).unwrap(), parts);
    assert!(serde_json::from_str::<a2a::Part>(r#"{"kind": "text"}"#).is_err());
}

#[test]
fn a2a_message_send_params_and_task() {
    let params = json!({
        "message": {"kind": "message", "role": "user", "messageId": "9229e770-767c-417b-a0b0-f0741243c589",
            "contextId": "c295ea44-7543-4f78-b524-7a38915ad6e4",
            "parts": [{"kind": "text", "text": "tell me a joke"}], "metadata": {}},
        "configuration": {"acceptedOutputModes": ["text/plain"], "blocking": true,
            "pushNotificationConfig": {"url": "https://client.example.com/webhook/a2a-notifications",
                "token": "secure-client-token-for-task-aaa"}},
        "metadata": {}
    });
    let request: a2a::MessageSendParams = parse(params.clone());
    assert_eq!(
        request.message.context_id.as_deref(),
        Some("c295ea44-7543-4f78-b524-7a38915ad6e4")
    );
    assert!(
        request
            .configuration
            .as_ref()
            .unwrap()
            .push_notification_config
            .is_some()
    );
    assert_eq!(serde_json::to_value(&request).unwrap(), params);

    let task = json!({
        "id": "363422be-b0f9-4692-a24d-278670e7c7f1",
        "contextId": "c295ea44-7543-4f78-b524-7a38915ad6e4",
        "status": {"state": "completed", "timestamp": "2025-04-02T16:59:35.331844"},
        "artifacts": [{"artifactId": "9b6934dd-37e3-4eb1-8766-962efaab63a1", "name": "joke",
            "parts": [{"kind": "text", "text": "Why did the chicken cross the road? To get to the other side!"}]}],
        "history": [{"role": "user", "parts": [{"kind": "text", "text": "tell me a joke"}],
            "messageId": "9229e770-767c-417b-a0b0-f0741243c589",
            "taskId": "363422be-b0f9-4692-a24d-278670e7c7f1",
            "contextId": "c295ea44-7543-4f78-b524-7a38915ad6e4"}],
        "kind": "task",
        "metadata": {}
    });
    let parsed: a2a::Task = parse(task.clone());
    assert_eq!(parsed.status.state, "completed");
    assert!(matches!(
        parsed.artifacts.as_ref().unwrap()[0].parts[0],
        a2a::Part::Text(_)
    ));
    assert!(parsed.history.as_ref().unwrap()[0].kind.is_none());
    assert_eq!(serde_json::to_value(&parsed).unwrap(), task);
}

#[test]
fn a2a_known_fields_match_struct_fields() {
    assert_known_fields::<a2a::MessageSendParams>(
        json!({
            "message": {"kind": "message", "role": "user", "messageId": "m1",
                "parts": [{"kind": "text", "text": "hi"}]},
            "configuration": {"historyLength": 2},
            "metadata": {"trace": "t1"}
        }),
        a2a::MessageSendParams::KNOWN_FIELDS,
    );
    assert_round_trip::<a2a::Message>(json!({
        "role": "agent", "parts": [{"kind": "text", "text": "ok"}], "messageId": "m2",
        "taskId": "t1", "contextId": "c1", "extensions": ["https://example.com/ext"],
        "referenceTaskIds": ["t0"], "kind": "message"
    }));
}
