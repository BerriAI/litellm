use litellm_protocol::messages;
use serde_json::json;

#[test]
fn stream_events_parse_all_kinds() {
    let message_start = json!({
        "type": "message_start",
        "message": {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-5-sonnet-20250219",
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {"input_tokens": 10, "output_tokens": 0}
        }
    });

    let event: messages::StreamEvent = serde_json::from_value(message_start.clone()).unwrap();
    assert_eq!(serde_json::to_value(event).unwrap(), message_start);

    let text_delta = json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Hello"}
    });
    let event: messages::StreamEvent = serde_json::from_value(text_delta.clone()).unwrap();
    assert_eq!(serde_json::to_value(event).unwrap(), text_delta);

    let thinking_delta = json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "thinking_delta", "thinking": "Let me think"}
    });
    let event: messages::StreamEvent = serde_json::from_value(thinking_delta.clone()).unwrap();
    assert_eq!(serde_json::to_value(event).unwrap(), thinking_delta);

    let input_json_delta = json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": "{\"key\":"}
    });
    let event: messages::StreamEvent = serde_json::from_value(input_json_delta.clone()).unwrap();
    assert_eq!(serde_json::to_value(event).unwrap(), input_json_delta);

    let signature_delta = json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "signature_delta", "signature": "sig_data"}
    });
    let event: messages::StreamEvent = serde_json::from_value(signature_delta.clone()).unwrap();
    assert_eq!(serde_json::to_value(event).unwrap(), signature_delta);
}

#[test]
fn thinking_signature_roundtrips() {
    let thinking_block = json!({
        "type": "thinking",
        "thinking": "I need to analyze this carefully",
        "signature": "authenticated_signature_here"
    });

    let block: messages::ContentBlock = serde_json::from_value(thinking_block.clone()).unwrap();
    assert_eq!(serde_json::to_value(block).unwrap(), thinking_block);
}

#[test]
fn cache_control_ttl_1h() {
    let cache_control = json!({
        "type": "ephemeral",
        "ttl": "3600"
    });

    let cc: messages::CacheControl = serde_json::from_value(cache_control.clone()).unwrap();
    assert_eq!(serde_json::to_value(cc).unwrap(), cache_control);
}

#[test]
fn usage_null_roundtrips() {
    // Test controller ruling (b): usage field with explicit null
    let response_with_null_usage = json!({
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet-20250219",
        "content": [{"type": "text", "text": "Hello"}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": null
    });

    let response: messages::Response =
        serde_json::from_value(response_with_null_usage.clone()).unwrap();
    let serialized = serde_json::to_value(response).unwrap();
    // Explicit null should be preserved
    assert_eq!(serialized.get("usage"), Some(&json!(null)));
}

#[test]
fn unknown_content_block_type_fallback() {
    // Test controller ruling (a): unknown content block type should not fail parsing
    let unknown_block = json!({
        "type": "future_block_type",
        "some_field": "value",
        "nested": {"data": 123}
    });

    let block: messages::ContentBlock = serde_json::from_value(unknown_block.clone()).unwrap();
    // Should roundtrip unchanged
    assert_eq!(serde_json::to_value(block).unwrap(), unknown_block);
}
