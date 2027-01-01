//! Counts the content blocks of OpenAI or Anthropic style `messages` by type, never their content.

use std::collections::BTreeMap;

use serde::{Deserialize, de::IgnoredAny};

use crate::records::{BlockCounts, BlockType};

#[derive(Debug, Deserialize)]
pub struct Message<'a> {
    role: &'a str,
    #[serde(default, borrow)]
    content: Option<Content<'a>>,
    #[serde(default)]
    tool_calls: Option<Vec<IgnoredAny>>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Content<'a> {
    Text(#[expect(dead_code, reason = "only the shape of the content is counted")] &'a str),
    #[serde(borrow)]
    Parts(Vec<Part<'a>>),
}

#[derive(Debug, Deserialize)]
struct Part<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
}

fn part_type(kind: &str) -> BlockType {
    match kind {
        "text" | "input_text" => BlockType::Text,
        "image" | "image_url" | "input_image" => BlockType::Image,
        "input_audio" | "audio" => BlockType::Audio,
        "file" | "document" | "input_file" => BlockType::File,
        "tool_use" => BlockType::ToolUse,
        "tool_result" => BlockType::ToolResult,
        "thinking" | "redacted_thinking" => BlockType::Thinking,
        _ => BlockType::Other,
    }
}

impl Message<'_> {
    fn blocks(&self) -> impl Iterator<Item = BlockType> + '_ {
        let content: Vec<BlockType> = match &self.content {
            Some(Content::Text(_)) if self.role == "tool" => vec![BlockType::ToolResult],
            Some(Content::Text(_)) => vec![BlockType::Text],
            Some(Content::Parts(parts)) => parts.iter().map(|part| part_type(part.kind)).collect(),
            None => vec![],
        };
        let tool_calls = self.tool_calls.as_ref().map_or(0, Vec::len);
        content
            .into_iter()
            .chain(std::iter::repeat_n(BlockType::ToolUse, tool_calls))
    }
}

pub fn count_blocks(messages: &[Message<'_>]) -> BlockCounts {
    let by_type = messages.iter().flat_map(Message::blocks).fold(
        BTreeMap::<BlockType, u64>::new(),
        |mut counts, block| {
            *counts.entry(block).or_default() += 1;
            counts
        },
    );
    BlockCounts {
        total: by_type.values().sum(),
        by_type: by_type.into_iter().collect(),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::openai_text_and_tool_calls(
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "a"}, {"id": "b"}]},
            {"role": "tool", "content": "42"},
        ]),
        3 + 1,
        vec![(BlockType::Text, 1), (BlockType::ToolResult, 1), (BlockType::ToolUse, 2)]
    )]
    #[case::anthropic_parts(
        json!([
            {"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image", "source": {}}]},
            {"role": "assistant", "content": [{"type": "redacted_thinking"}, {"type": "server_tool_use"}]},
        ]),
        4,
        vec![(BlockType::Image, 1), (BlockType::Other, 1), (BlockType::Text, 1), (BlockType::Thinking, 1)]
    )]
    fn blocks_are_counted_by_type(
        #[case] messages: serde_json::Value,
        #[case] total: u64,
        #[case] by_type: Vec<(BlockType, u64)>,
    ) {
        let messages: Vec<Message> = Vec::deserialize(&messages).unwrap();
        assert_eq!(count_blocks(&messages), BlockCounts { total, by_type });
    }
}
