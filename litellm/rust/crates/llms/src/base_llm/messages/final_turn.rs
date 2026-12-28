//! The final turn of a Messages conversation is every message after the last user message that
//! holds no `tool_result` block. These helpers tell whether its first assistant message opens with
//! a block the caller's check accepts, read from typed messages or from a raw request body.

use litellm_llms_types::{
    formats::messages::{ContentBlock, ContentBlockType, Message},
    recognized::Recognized,
};
use serde_json::Value;

const CONTENT: &str = "content";

fn raw_block_type(block: &Value) -> Option<&str> {
    block.get("type").and_then(Value::as_str)
}

pub fn is_unsigned_thinking_block(block: &ContentBlock) -> bool {
    block.is_type(ContentBlockType::Thinking)
        && block.signature.as_deref().is_none_or(str::is_empty)
}

pub fn is_raw_unsigned_thinking_block(block: &Value) -> bool {
    raw_block_type(block) == Some("thinking")
        && block
            .get("signature")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
}

fn continues_the_final_turn(message: &Recognized<Message>) -> bool {
    match message {
        Recognized::Known(message) => {
            message.role != "user"
                || message
                    .blocks()
                    .iter()
                    .any(|block| block.is_type(ContentBlockType::ToolResult))
        }
        Recognized::Unrecognized(message) => raw_continues_the_final_turn(message),
    }
}

fn raw_continues_the_final_turn(message: &Value) -> bool {
    message.get("role").and_then(Value::as_str) != Some("user")
        || message
            .get(CONTENT)
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks
                    .iter()
                    .any(|block| raw_block_type(block) == Some("tool_result"))
            })
}

fn is_assistant(message: &Recognized<Message>) -> bool {
    match message {
        Recognized::Known(message) => message.role == "assistant",
        Recognized::Unrecognized(message) => raw_is_assistant(message),
    }
}

fn raw_is_assistant(message: &Value) -> bool {
    message.get("role").and_then(Value::as_str) == Some("assistant")
}

pub fn is_thinking_block(block: &ContentBlock) -> bool {
    block.is_type(ContentBlockType::Thinking) || block.is_type(ContentBlockType::RedactedThinking)
}

pub fn is_raw_thinking_block(block: &Value) -> bool {
    matches!(
        raw_block_type(block),
        Some("thinking" | "redacted_thinking")
    )
}

fn opens_with(
    message: &Recognized<Message>,
    is_opener: fn(&ContentBlock) -> bool,
    is_raw_opener: fn(&Value) -> bool,
) -> bool {
    match message {
        Recognized::Known(message) => message.blocks().first().is_some_and(is_opener),
        Recognized::Unrecognized(message) => raw_opens_with(message, is_raw_opener),
    }
}

fn raw_opens_with(message: &Value, is_raw_opener: fn(&Value) -> bool) -> bool {
    message
        .get(CONTENT)
        .and_then(Value::as_array)
        .and_then(|blocks| blocks.first())
        .is_some_and(is_raw_opener)
}

pub fn final_turn_opens_with(
    messages: &[Recognized<Message>],
    is_opener: fn(&ContentBlock) -> bool,
    is_raw_opener: fn(&Value) -> bool,
) -> bool {
    messages
        .iter()
        .rev()
        .take_while(|message| continues_the_final_turn(message))
        .filter(|message| is_assistant(message))
        .last()
        .is_some_and(|message| opens_with(message, is_opener, is_raw_opener))
}

pub fn final_turn_opens_with_thinking(messages: &[Recognized<Message>]) -> bool {
    final_turn_opens_with(messages, is_thinking_block, is_raw_thinking_block)
}

pub fn final_turn_opens_with_unsigned_thinking(messages: &[Recognized<Message>]) -> bool {
    final_turn_opens_with(
        messages,
        is_unsigned_thinking_block,
        is_raw_unsigned_thinking_block,
    )
}

pub fn raw_final_turn_opens_with(
    messages: Option<&Value>,
    is_raw_opener: fn(&Value) -> bool,
) -> bool {
    messages
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .rev()
        .take_while(|message| raw_continues_the_final_turn(message))
        .filter(|message| raw_is_assistant(message))
        .last()
        .is_some_and(|message| raw_opens_with(message, is_raw_opener))
}
