//! What the replay of a shadow evaluation reads of a turn (design §8.24.7): the judgeable text of
//! a reply on each of the three sampled surfaces, which requests cannot be replayed, the request
//! of an arm and the request of the judge.

use litellm_domain::smart_routing::shadow::{
    JUDGE_MAX_OUTPUT_TOKENS, Surface, conversation_text, judge_request, replay_request, replayable,
    reply_text, tool_definitions_text,
};
use serde_json::json;

#[test]
fn chat_reply_is_the_prose_and_then_every_tool_call() {
    let prose = json!({"choices": [{"message": {"content": "hello"}}]});
    assert_eq!(reply_text(Surface::Chat, &prose), "hello");
    let calls = json!({"choices": [{"message": {
        "content": null,
        "tool_calls": [
            {"function": {"name": "read", "arguments": "{\"path\":\"a\"}"}},
            {"custom": {"name": "grep", "input": "x"}},
        ],
    }}]});
    assert_eq!(
        reply_text(Surface::Chat, &calls),
        "[tool call] read({\"path\":\"a\"}), [tool call] grep(x)"
    );
    let both = json!({"choices": [{"message": {
        "content": [{"type": "text", "text": "ok"}],
        "tool_calls": [{"function": {"name": "run", "arguments": "{}"}}],
    }}]});
    assert_eq!(reply_text(Surface::Chat, &both), "ok [tool call] run({})");
    let legacy = json!({"choices": [{"message": {
        "content": "", "function_call": {"name": "old", "arguments": "{}"},
    }}]});
    assert_eq!(reply_text(Surface::Chat, &legacy), "[tool call] old({})");
}

#[test]
fn a_chat_reply_with_neither_text_nor_tool_call_is_empty() {
    assert_eq!(reply_text(Surface::Chat, &json!({"choices": []})), "");
    assert_eq!(
        reply_text(
            Surface::Chat,
            &json!({"choices": [{"message": {"content": null}}]})
        ),
        ""
    );
}

#[test]
fn messages_reply_joins_text_blocks_and_serializes_tool_use() {
    let response = json!({"content": [
        {"type": "thinking", "thinking": "hidden"},
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
        {"type": "tool_use", "name": "read", "input": {"path": "x"}},
    ]});
    assert_eq!(
        reply_text(Surface::Messages, &response),
        "ab [tool call] read({\"path\":\"x\"})"
    );
}

#[test]
fn responses_reply_reads_output_text_and_function_calls_only() {
    let response = json!({"output": [
        {"type": "reasoning", "summary": []},
        {"type": "message", "content": [{"type": "output_text", "text": "done"}]},
        {"type": "function_call", "name": "run", "arguments": "{}"},
        {"type": "custom_tool_call", "name": "patch", "input": "diff"},
    ]});
    assert_eq!(
        reply_text(Surface::Responses, &response),
        "done [tool call] run({}), [tool call] patch(diff)"
    );
}

#[test]
fn a_hosted_web_search_cannot_be_replayed_and_a_function_tool_can() {
    assert!(replayable(&json!({"messages": []})));
    assert!(replayable(
        &json!({"tools": [{"type": "function", "function": {"name": "f"}}]})
    ));
    assert!(!replayable(&json!({"web_search_options": {}})));
    assert!(!replayable(
        &json!({"tools": [{"type": "web_search_preview"}]})
    ));
}

#[test]
fn an_arm_request_is_one_non_streamed_call_to_its_model_without_caller_metadata() {
    let chat = json!({
        "model": "original", "stream": true, "stream_options": {"include_usage": true},
        "metadata": {"k": "v"}, "user": "someone", "temperature": 0.2,
        "messages": [{"role": "user", "content": "hi"}],
    });
    let request = replay_request(&chat, "smart-router");
    assert_eq!(
        request,
        json!({
            "model": "smart-router", "stream": false, "temperature": 0.2,
            "messages": [{"role": "user", "content": "hi"}],
        })
    );
}

#[test]
fn the_judge_request_is_deterministic_and_bounded() {
    let request = judge_request("judge", "which?");
    assert_eq!(request["temperature"], 0);
    assert_eq!(request["max_tokens"], JUDGE_MAX_OUTPUT_TOKENS);
    assert_eq!(request["stream"], false);
    assert_eq!(request["model"], "judge");
    assert_eq!(request["messages"][1]["content"], "which?");
    assert!(request.get("tools").is_none());
}

#[test]
fn the_conversation_and_the_tool_definitions_read_as_text() {
    let chat = json!({
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        ],
        "tools": [{"type": "function", "function": {"name": "f"}}],
    });
    assert_eq!(conversation_text(&chat), "system: be brief\nuser: hi");
    assert!(tool_definitions_text(&chat).contains("\"name\":\"f\""));
    assert_eq!(tool_definitions_text(&json!({"tools": []})), "");
}
