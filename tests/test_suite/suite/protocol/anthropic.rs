//! Payloads are taken from the Anthropic Messages API docs (platform.claude.com: Messages create
//! and count_tokens reference, streaming, tool use, vision, PDF, citations, search results and
//! prompt caching pages, read 2026-11-02) unless a test says otherwise.

use super::{assert_known_fields, assert_round_trip, parse};
use litellm_protocol::{
    ContentSource,
    messages::{
        self, ContentBlock, CountTokensRequest, CountTokensResponse, Delta, Request, Response,
        StreamEvent,
    },
};
use serde_json::{Value, json};

fn event(wire: Value) -> StreamEvent {
    let parsed: StreamEvent = parse(wire.clone());
    assert_eq!(serde_json::to_value(&parsed).unwrap(), wire);
    parsed
}

#[test]
fn stream_events_parse_all_kinds() {
    let StreamEvent::MessageStart(start) = event(json!({
        "type": "message_start",
        "message": {"id": "msg_014p7gG3wDgGV9EUtLvnow3U", "type": "message", "role": "assistant",
            "model": "claude-opus-5", "stop_sequence": null,
            "usage": {"input_tokens": 472, "output_tokens": 2}, "content": [], "stop_reason": null}
    })) else {
        panic!("message_start");
    };
    assert!(start.message.stop_reason.value().is_none());
    let usage = start.message.usage.value().unwrap();
    assert_eq!(usage.input_tokens.value(), Some(&472));
    assert_eq!(usage.output_tokens, Some(2));

    let StreamEvent::ContentBlockStart(text_start) = event(json!({
        "type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}
    })) else {
        panic!("content_block_start");
    };
    assert!(matches!(text_start.content_block, ContentBlock::Text(ref t) if t.text.is_empty()));

    assert!(matches!(
        event(json!({"type": "ping"})),
        StreamEvent::Ping(_)
    ));

    let StreamEvent::ContentBlockDelta(text) = event(json!({
        "type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Okay"}
    })) else {
        panic!("text_delta");
    };
    assert!(matches!(text.delta, Delta::Text(ref d) if d.text == "Okay"));

    assert!(matches!(
        event(json!({"type": "content_block_stop", "index": 0})),
        StreamEvent::ContentBlockStop(ref stop) if stop.index == 0
    ));

    let StreamEvent::ContentBlockStart(tool_start) = event(json!({
        "type": "content_block_start", "index": 1,
        "content_block": {"type": "tool_use", "id": "toolu_01T1x1fJ34qAmk2tNTrN7Up6",
            "name": "get_weather", "input": {}}
    })) else {
        panic!("tool_use start");
    };
    let ContentBlock::ToolUse(tool) = tool_start.content_block else {
        panic!("tool_use block");
    };
    assert_eq!(tool.name, "get_weather");
    assert_eq!(tool.input.get(), "{}");

    let StreamEvent::ContentBlockDelta(json_delta) = event(json!({
        "type": "content_block_delta", "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": "{\"location\":"}
    })) else {
        panic!("input_json_delta");
    };
    assert!(
        matches!(json_delta.delta, Delta::InputJson(ref d) if d.partial_json == "{\"location\":")
    );

    let StreamEvent::ContentBlockDelta(thinking) = event(json!({
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "thinking_delta", "thinking": "\n462 = 3 × 147 + 21"}
    })) else {
        panic!("thinking_delta");
    };
    assert!(matches!(thinking.delta, Delta::Thinking(ref d) if d.thinking.ends_with("21")));

    let StreamEvent::ContentBlockDelta(signature) = event(json!({
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "signature_delta",
            "signature": "EqQBCgIYAhIM1gbcDa9GJwZA2b3hGgxBdjrkzLoky3dl1pkiMOYds..."}
    })) else {
        panic!("signature_delta");
    };
    assert!(matches!(signature.delta, Delta::Signature(ref d) if d.signature.starts_with("EqQB")));

    let StreamEvent::MessageDelta(delta) = event(json!({
        "type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null},
        "usage": {"output_tokens": 89}
    })) else {
        panic!("message_delta");
    };
    assert_eq!(
        delta.delta.stop_reason.value().map(String::as_str),
        Some("tool_use")
    );
    let usage = delta.usage.unwrap();
    assert_eq!(usage.output_tokens, Some(89));
    assert!(usage.input_tokens.is_absent());

    assert!(matches!(
        event(json!({"type": "message_stop"})),
        StreamEvent::MessageStop(_)
    ));

    let StreamEvent::Error(error) = event(json!({
        "type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}
    })) else {
        panic!("error");
    };
    assert_eq!(error.error.kind, "overloaded_error");
}

#[test]
fn citations_delta_carries_one_citation() {
    let StreamEvent::ContentBlockDelta(delta) = event(json!({
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "citations_delta", "citation": {
            "type": "char_location", "cited_text": "The grass is green. The sky is blue.",
            "document_index": 0, "document_title": "My Document", "end_char_index": 0,
            "file_id": "file_011CNha8iCJcU1wXNR6q4V8w", "start_char_index": 0}}
    })) else {
        panic!("citations_delta");
    };
    let Delta::Citations(citations) = delta.delta else {
        panic!("citations variant");
    };
    assert_eq!(citations.citation["type"], "char_location");
}

#[test]
fn server_tool_stream_keeps_result_blocks_and_usage_details() {
    let StreamEvent::ContentBlockStart(start) = event(json!({
        "type": "content_block_start", "index": 1,
        "content_block": {"type": "server_tool_use", "id": "srvtoolu_014hJH82Qum7Td6UV8gDXThB",
            "name": "web_search", "input": {}}
    })) else {
        panic!("server_tool_use start");
    };
    assert!(
        matches!(start.content_block, ContentBlock::ServerToolUse(ref s) if s.name == "web_search")
    );

    let StreamEvent::ContentBlockStart(result) = event(json!({
        "type": "content_block_start", "index": 2,
        "content_block": {"type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_014hJH82Qum7Td6UV8gDXThB",
            "content": [{"type": "web_search_result",
                "title": "Weather in New York City in May 2025 (New York) - detailed Weather Forecast for a month",
                "url": "https://world-weather.info/forecast/usa/new_york/may-2025/",
                "encrypted_content": "Ev0DCioIAxgCIiQ3NmU4ZmI4OC1k...", "page_age": null}]}
    })) else {
        panic!("web_search_tool_result start");
    };
    assert!(matches!(result.content_block, ContentBlock::Other(_)));

    let StreamEvent::MessageDelta(delta) = event(json!({
        "type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null},
        "usage": {"input_tokens": 10682, "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0, "output_tokens": 510,
            "server_tool_use": {"web_search_requests": 1}}
    })) else {
        panic!("message_delta");
    };
    let usage = delta.usage.unwrap();
    assert_eq!(usage.input_tokens.value(), Some(&10682));
    assert_eq!(usage.cache_read_input_tokens.value(), Some(&0));
    assert_eq!(
        usage.extra["server_tool_use"],
        json!({"web_search_requests": 1})
    );
}

#[test]
fn message_start_without_usage_and_delta_without_usage() {
    let StreamEvent::MessageStart(start) = event(json!({
        "type": "message_start",
        "message": {"id": "msg_01...", "type": "message", "role": "assistant", "content": [],
            "model": "claude-opus-5-5", "stop_reason": null, "stop_sequence": null}
    })) else {
        panic!("message_start");
    };
    assert!(start.message.usage.is_absent());
    let StreamEvent::ContentBlockStart(thinking) = event(json!({
        "type": "content_block_start", "index": 0,
        "content_block": {"type": "thinking", "thinking": "", "signature": ""}
    })) else {
        panic!("thinking start");
    };
    assert!(
        matches!(thinking.content_block, ContentBlock::Thinking(ref t) if t.signature.as_deref() == Some(""))
    );
    let StreamEvent::MessageDelta(delta) = event(json!({
        "type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}
    })) else {
        panic!("message_delta");
    };
    assert!(delta.usage.is_none());
}

/// The event and delta types here are made up: the streaming docs say new event types may be
/// added and must be handled gracefully.
#[test]
fn unknown_stream_event_and_delta_are_kept_verbatim() {
    let unknown = json!({"type": "message_checkpoint", "index": 3, "data": {"k": [1, 2]}});
    assert!(matches!(event(unknown), StreamEvent::Other(_)));

    let StreamEvent::ContentBlockDelta(delta) = event(json!({
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "compaction_delta", "content": "summary"}
    })) else {
        panic!("content_block_delta");
    };
    assert!(matches!(delta.delta, Delta::Other(_)));

    let StreamEvent::MessageStop(stop) = event(json!({
        "type": "message_stop", "usage": {"output_tokens": 15}
    })) else {
        panic!("message_stop");
    };
    assert_eq!(stop.usage.unwrap().output_tokens, Some(15));
}

#[test]
fn stream_event_without_type_is_rejected() {
    assert!(serde_json::from_str::<StreamEvent>(r#"{"index": 0}"#).is_err());
    assert!(
        serde_json::from_str::<StreamEvent>(r#"{"type": "content_block_stop"}"#).is_err(),
        "a known event missing a required field is an error, not Other"
    );
}

#[test]
fn response_official_example_round_trips_with_nulls() {
    let wire = json!({
        "id": "msg_013Zva2CMHLNnXjNJJKqJ2EF",
        "container": {"id": "container_011CpZohnwH4vuy7gazohgSP",
            "expires_at": "2019-12-27T18:11:19.117Z",
            "skills": [{"skill_id": "pdf", "type": "anthropic", "version": "latest"}]},
        "content": [{"citations": [{"cited_text": "The grass is green. The sky is blue.",
                "document_index": 0, "document_title": "My Document", "end_char_index": 0,
                "file_id": "file_011CNha8iCJcU1wXNR6q4V8w", "start_char_index": 0,
                "type": "char_location"}],
            "text": "Hi! My name is Claude.", "type": "text"}],
        "diagnostics": {"cache_miss_reason": {"cache_missed_input_tokens": 0, "type": "model_changed"}},
        "model": "claude-opus-5-5",
        "role": "assistant",
        "stop_details": {"category": "cyber",
            "explanation": "This request was declined because it conflicts with Anthropic's Usage Policy.",
            "type": "refusal"},
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "type": "message",
        "usage": {"cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 0},
            "cache_creation_input_tokens": 2051, "cache_read_input_tokens": 2051,
            "inference_geo": "global", "input_tokens": 2095, "output_tokens": 503,
            "output_tokens_details": {"thinking_tokens": 0},
            "server_tool_use": {"web_fetch_requests": 2, "web_search_requests": 0},
            "service_tier": "standard", "speed": "standard"}
    });
    let response: Response = parse(wire.clone());
    assert!(
        matches!(response.content[0], ContentBlock::Text(ref t) if t.text == "Hi! My name is Claude.")
    );
    assert!(response.stop_sequence.value().is_none() && !response.stop_sequence.is_absent());
    let usage = response.usage.value().unwrap();
    assert_eq!(usage.cache_creation_input_tokens.value(), Some(&2051));
    assert_eq!(usage.output_tokens, Some(503));
    assert_eq!(serde_json::to_value(&response).unwrap(), wire);
}

/// `cache_creation_input_tokens` and `usage` are typed `number or null` / nullable by the API;
/// an explicit `null` must reach the client as `null`, not vanish.
#[test]
fn explicit_null_usage_and_counts_round_trip() {
    assert_round_trip::<Response>(json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": "Hello"}],
        "stop_reason": "end_turn", "stop_sequence": null, "usage": null
    }));
    let response: Response = parse(json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [], "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 5, "output_tokens": 1,
            "cache_creation_input_tokens": null, "cache_read_input_tokens": null}
    }));
    let usage = response.usage.value().unwrap();
    assert!(usage.cache_read_input_tokens.value().is_none());
    assert_eq!(
        serde_json::to_value(usage).unwrap(),
        json!({"input_tokens": 5, "output_tokens": 1,
            "cache_creation_input_tokens": null, "cache_read_input_tokens": null})
    );
}

#[test]
fn thinking_signature_roundtrips() {
    let wire = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [
            {"type": "thinking",
             "thinking": "I need to find the GCD of 1071 and 462 using the Euclidean algorithm.",
             "signature": "EqQBCgIYAhIM1gbcDa9GJwZA2b3hGgxBdjrkzLoky3dl1pkiMOYds..."},
            {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3rAFBa8cr3qpPkNRj2YfWXGmKDxH4mPnZ5sQ7vB5URj"},
            {"type": "text", "text": "The greatest common divisor of 1071 and 462 is **21**."}
        ],
        "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 10, "output_tokens": 20}
    });
    let response: Response = parse(wire.clone());
    let ContentBlock::Thinking(ref thinking) = response.content[0] else {
        panic!("thinking");
    };
    assert_eq!(
        thinking.signature.as_deref(),
        Some("EqQBCgIYAhIM1gbcDa9GJwZA2b3hGgxBdjrkzLoky3dl1pkiMOYds...")
    );
    assert!(
        matches!(response.content[1], ContentBlock::RedactedThinking(ref r) if r.data.starts_with("EmwK"))
    );
    assert_eq!(serde_json::to_value(&response).unwrap(), wire);
}

#[test]
fn cache_control_ttl_1h() {
    let wire = json!({
        "model": "claude-opus-5-5", "max_tokens": 1024,
        "system": [{"type": "text", "text": "You are an AI assistant tasked with analyzing literary works.",
            "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        "messages": [{"role": "user", "content": [{"type": "text",
            "text": "Analyze the major themes in Pride and Prejudice.",
            "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]
    });
    let request: Request = parse(wire.clone());
    let system: messages::Content =
        serde_json::from_str(request.system.as_ref().unwrap().get()).unwrap();
    let messages::Content::Blocks(blocks) = system else {
        panic!("system blocks");
    };
    let ContentBlock::Text(ref text) = blocks[0] else {
        panic!("text block");
    };
    let cache = text.cache_control.as_ref().unwrap();
    assert_eq!(
        (cache.kind.as_str(), cache.ttl.as_deref()),
        ("ephemeral", Some("1h"))
    );
    assert_eq!(serde_json::to_value(&request).unwrap(), wire);
}

#[test]
fn tool_use_and_tool_result_history_parses_on_demand() {
    let wire = json!({
        "model": "claude-opus-5-5", "max_tokens": 1024,
        "tools": [{"name": "get_weather",
            "description": "Get the current weather in a given location",
            "input_schema": {"type": "object",
                "properties": {"location": {"type": "string",
                    "description": "The city and state, e.g. San Francisco, CA"}},
                "required": ["location"]}}],
        "messages": [
            {"role": "user", "content": "What's the weather like in San Francisco?"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "I'll check the current weather in San Francisco for you."},
                {"type": "tool_use", "id": "toolu_01A09q90qw90lq917835lq9", "name": "get_weather",
                 "input": {"location": "San Francisco, CA"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01A09q90qw90lq917835lq9",
                 "content": "15 degrees"},
                {"type": "tool_result", "tool_use_id": "toolu_02", "is_error": true,
                 "content": [{"type": "text", "text": "Error: location not found"}]}]}
        ]
    });
    let request: Request = parse(wire.clone());
    assert!(matches!(
        request.messages[0].parsed_content().unwrap(),
        messages::Content::Text(ref t) if t.starts_with("What's the weather")
    ));
    let messages::Content::Blocks(assistant) = request.messages[1].parsed_content().unwrap() else {
        panic!("assistant blocks");
    };
    let ContentBlock::ToolUse(ref call) = assistant[1] else {
        panic!("tool_use");
    };
    assert_eq!(call.id, "toolu_01A09q90qw90lq917835lq9");
    assert_eq!(call.input.get(), r#"{"location":"San Francisco, CA"}"#);
    let messages::Content::Blocks(results) = request.messages[2].parsed_content().unwrap() else {
        panic!("user blocks");
    };
    let ContentBlock::ToolResult(ref ok) = results[0] else {
        panic!("tool_result");
    };
    assert_eq!(ok.content.as_ref().unwrap().get(), r#""15 degrees""#);
    assert_eq!(ok.is_error, None);
    assert!(matches!(results[1], ContentBlock::ToolResult(ref err) if err.is_error == Some(true)));
    let tool = &request.tools.as_ref().unwrap()[0];
    assert!(tool.is_custom());
    assert!(tool.input_schema.is_some());
    assert_eq!(serde_json::to_value(&request).unwrap(), wire);
}

#[test]
fn image_document_and_search_result_blocks_use_shared_content_source() {
    let content = json!([
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQSkZJRg=="}},
        {"type": "image", "source": {"type": "url",
            "url": "https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg"}},
        {"type": "document", "source": {"type": "url",
            "url": "https://assets.anthropic.com/m/1cd9d098ac3e6467/original/Claude-3-Model-Card-October-Addendum.pdf"}},
        {"type": "document",
         "source": {"type": "text", "media_type": "text/plain", "data": "The grass is green. The sky is blue."},
         "title": "My Document", "context": "This is a trustworthy document.",
         "citations": {"enabled": true}},
        {"type": "document", "source": {"type": "file", "file_id": "file_011CNha8iCJcU1wXNR6q4V8w"},
         "cache_control": {"type": "ephemeral"}},
        {"type": "search_result", "source": "https://docs.company.com/api-reference",
         "title": "API Reference - Authentication",
         "content": [{"type": "text", "text": "All API requests must include an API key in the Authorization header."}],
         "citations": {"enabled": true}},
        {"type": "text", "text": "What color is the grass and sky?"}
    ]);
    let blocks: Vec<ContentBlock> = parse(content.clone());
    assert!(matches!(
        blocks[0],
        ContentBlock::Image(ref image)
            if matches!(image.source, ContentSource::Base64 { ref media_type, .. } if media_type == "image/jpeg")
    ));
    assert!(
        matches!(blocks[1], ContentBlock::Image(ref i) if matches!(i.source, ContentSource::Url { .. }))
    );
    assert!(
        matches!(blocks[2], ContentBlock::Document(ref d) if matches!(d.source, ContentSource::Url { .. }))
    );
    let ContentBlock::Document(ref cited) = blocks[3] else {
        panic!("text document");
    };
    assert!(
        matches!(cited.source, ContentSource::Text { ref data, .. } if data.starts_with("The grass"))
    );
    assert_eq!(cited.title.as_deref(), Some("My Document"));
    assert_eq!(cited.citations.as_ref().unwrap().enabled, Some(true));
    assert!(matches!(
        blocks[4],
        ContentBlock::Document(ref d)
            if matches!(d.source, ContentSource::File { .. }) && d.cache_control.is_some()
    ));
    assert!(
        matches!(blocks[5], ContentBlock::SearchResult(ref s) if s.title == "API Reference - Authentication")
    );
    assert_eq!(serde_json::to_value(&blocks).unwrap(), content);
}

#[test]
fn server_tools_parse_without_input_schema() {
    let wire = json!({
        "model": "claude-opus-5-5", "max_tokens": 1024,
        "messages": [{"role": "user", "content": "What's the weather in NYC?"}],
        "tools": [
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 5},
            {"type": "bash_20250124", "name": "bash"},
            {"type": "custom", "name": "get_stock_price",
             "description": "Get the current stock price for a given ticker symbol.",
             "input_schema": {"type": "object",
                "properties": {"ticker": {"type": "string",
                    "description": "The stock ticker symbol, e.g. AAPL"}},
                "required": ["ticker"]}}
        ],
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": true}
    });
    let request: Request = parse(wire.clone());
    let tools = request.tools.as_ref().unwrap();
    assert!(!tools[0].is_custom() && tools[0].input_schema.is_none());
    assert_eq!(tools[0].extra["max_uses"], 5);
    assert!(!tools[1].is_custom());
    assert!(tools[2].is_custom() && tools[2].input_schema.is_some());
    let choice = request.tool_choice.as_ref().unwrap();
    assert_eq!(
        (choice.kind.as_str(), choice.disable_parallel_tool_use),
        ("auto", Some(true))
    );
    assert_eq!(serde_json::to_value(&request).unwrap(), wire);
}

#[test]
fn unknown_content_block_is_kept_and_malformed_known_block_is_rejected() {
    let container_upload =
        json!({"type": "container_upload", "file_id": "file_011CNha8iCJcU1wXNR6q4V8w"});
    let block: ContentBlock = parse(container_upload.clone());
    assert!(matches!(block, ContentBlock::Other(_)));
    assert_eq!(serde_json::to_value(&block).unwrap(), container_upload);

    let request: Request = parse(json!({
        "model": "claude-opus-5-5", "max_tokens": 16,
        "messages": [{"role": "user", "content": [{"type": "tool_use", "name": "get_weather", "input": {}}]}]
    }));
    assert!(
        request.messages[0].parsed_content().is_err(),
        "tool_use without id"
    );
    assert!(serde_json::from_str::<ContentBlock>(r#"{"text": "no type"}"#).is_err());
}

#[test]
fn messages_known_fields_match_struct_fields() {
    assert_known_fields::<Request>(
        json!({
            "model": "claude-opus-5-5",
            "messages": [{"role": "user", "content": "Hello, world"}],
            "max_tokens": 1024,
            "system": [{"type": "text", "text": "Today's date is 2024-06-01."}],
            "metadata": {"user_id": "13803d75-b4b5-4c3e-b2a2-6f21399b021b"},
            "stop_sequences": ["\n\nHuman:"],
            "stream": false,
            "temperature": 1.0,
            "top_k": 5,
            "top_p": 0.7,
            "tool_choice": {"type": "tool", "name": "get_weather"},
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "output_config": {"effort": "high"},
            "service_tier": "auto",
            "container": "container_011CpZohnwH4vuy7gazohgSP",
            "mcp_servers": [{"type": "url", "url": "https://example-server.modelcontextprotocol.io/sse",
                "name": "example-mcp"}],
            "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
            "cache_control": {"type": "ephemeral"},
            "inference_geo": "us",
            "speed": "standard",
            "diagnostics": {"previous_message_id": "msg_013Zva2CMHLNnXjNJJKqJ2EF"}
        }),
        Request::KNOWN_FIELDS,
    );
    assert_known_fields::<CountTokensRequest>(
        json!({
            "model": "claude-opus-5-5",
            "messages": [{"content": "Hello, world", "role": "user"}],
            "system": [{"text": "Today's date is 2024-06-01.", "type": "text"}],
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "auto"},
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low"},
            "cache_control": {"type": "ephemeral"},
            "speed": "fast"
        }),
        CountTokensRequest::KNOWN_FIELDS,
    );
}

#[test]
fn count_tokens_request_and_response() {
    let request: CountTokensRequest = parse(json!({
        "messages": [{"content": "Hello, world", "role": "user"}],
        "model": "claude-opus-5-5",
        "system": [{"text": "Today's date is 2024-06-01.", "type": "text"}],
        "thinking": {"type": "adaptive"}
    }));
    assert_eq!(request.thinking.as_ref().unwrap().kind, "adaptive");
    assert!(request.extra.is_empty());
    let response: CountTokensResponse = parse(json!({"input_tokens": 2095}));
    assert_eq!(response.input_tokens, 2095);
    assert_round_trip::<CountTokensResponse>(json!({"input_tokens": 2095}));
}

#[test]
fn blocks_parse_from_value_as_well_as_text() {
    let block = json!({"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"location": "SF"}});
    let from_value: ContentBlock = serde_json::from_value(block.clone()).unwrap();
    assert!(
        matches!(from_value, ContentBlock::ToolUse(ref t) if t.input.get() == r#"{"location":"SF"}"#)
    );
    let from_value: StreamEvent = serde_json::from_value(json!({
        "type": "content_block_start", "index": 1, "content_block": block
    }))
    .unwrap();
    assert!(matches!(from_value, StreamEvent::ContentBlockStart(_)));
}
