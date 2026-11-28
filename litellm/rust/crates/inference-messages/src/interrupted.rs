//! The output a stream bills when it ends before its final `message_delta`, because its client
//! dropped it or its provider cut it short. Such a stream reports only `message_start`'s
//! placeholder output, so main assembles the answer it read and counts the output with a
//! tokenizer: `calculate_usage` counts the assembled content under the model the answer names, and
//! `_recover_interrupted_stream_output_tokens` recounts it under the model the request sent and
//! keeps the larger. The content is the text of every text block, then each tool call as the JSON
//! of the chat tool call it assembles into (`get_content_from_model_response`).
//!
//! An answer with a block main assembles any other way (thinking, a server tool call, a block
//! this port does not know) is left unpriced, for the host to price.

use serde_json::{Value, json};

/// Counts the output text of an interrupted stream under a model, as main's `token_counter`
/// picks a tokenizer for it. `None` when the text cannot be counted.
pub trait OutputCount: Send + Sync {
    fn count(&self, model: &str, text: &str) -> Option<u64>;
}

/// A tool call a stream began, its input as far as the stream sent it.
struct ToolCall {
    index: Option<u64>,
    id: String,
    name: String,
    arguments: String,
}

/// The output a stream sent so far, as main assembles it.
#[derive(Default)]
pub(crate) struct Output {
    text: String,
    tools: Vec<ToolCall>,
    /// A block began that main assembles in a way this port does not count.
    uncounted: bool,
}

impl Output {
    pub(crate) fn start_block(&mut self, index: Option<u64>, block: &Value) {
        let field = |name: &str| {
            block
                .get(name)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        match block.get("type").and_then(Value::as_str) {
            Some("text") => self.text.push_str(&field("text")),
            Some("tool_use") => self.tools.push(ToolCall {
                index,
                id: field("id"),
                name: field("name"),
                arguments: String::new(),
            }),
            _ => self.uncounted = true,
        }
    }

    pub(crate) fn text(&mut self, text: &str) {
        self.text.push_str(text);
    }

    pub(crate) fn tool_input(&mut self, index: Option<u64>, partial_json: &str) {
        if let Some(tool) = self.tools.iter_mut().rev().find(|tool| tool.index == index) {
            tool.arguments.push_str(partial_json);
        }
    }

    fn content(&self) -> String {
        let tools = self.tools.iter().map(|tool| {
            json!({
                "function": {"arguments": tool.arguments, "name": tool.name},
                "id": tool.id,
                "type": "function",
            })
            .to_string()
        });
        std::iter::once(self.text.clone()).chain(tools).collect()
    }

    /// The output tokens main bills for this output, `None` for output it counts another way.
    pub(crate) fn tokens(
        &self,
        counter: &dyn OutputCount,
        response_model: Option<&str>,
        request_model: &str,
    ) -> Option<u64> {
        if self.uncounted {
            return None;
        }
        let content = self.content();
        if content.is_empty() {
            return Some(0);
        }
        let count = |model: &str| counter.count(model, &content).unwrap_or(0);
        Some(count(response_model.unwrap_or_default()).max(count(request_model)))
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    /// Counts one token per character under `wide` and one per two characters under any other
    /// model, so a test can tell which model each count was made under.
    struct ByModel;

    impl OutputCount for ByModel {
        fn count(&self, model: &str, text: &str) -> Option<u64> {
            let characters = text.chars().count() as u64;
            Some(match model {
                "wide" => characters,
                _ => characters / 2,
            })
        }
    }

    fn output(blocks: &[(Option<u64>, Value)], text: &[&str], input: &[(u64, &str)]) -> Output {
        let mut output = Output::default();
        blocks
            .iter()
            .for_each(|(index, block)| output.start_block(*index, block));
        text.iter().for_each(|text| output.text(text));
        input
            .iter()
            .for_each(|(index, partial)| output.tool_input(Some(*index), partial));
        output
    }

    #[rstest]
    #[case::text_alone(
        output(&[(Some(0), json!({"type": "text", "text": ""}))], &["abcd", "ef"], &[]),
        "abcdef"
    )]
    #[case::a_tool_call_after_the_text_as_its_chat_tool_call(
        output(
            &[
                (Some(0), json!({"type": "text", "text": ""})),
                (Some(1), json!({"type": "tool_use", "id": "toolu_1", "name": "get", "input": {}})),
            ],
            &["hi"],
            &[(1, "{\"a\""), (1, ": 1")],
        ),
        r#"hi{"function":{"arguments":"{\"a\": 1","name":"get"},"id":"toolu_1","type":"function"}"#
    )]
    fn the_counted_content_is_the_text_then_each_tool_call(
        #[case] output: Output,
        #[case] content: &str,
    ) {
        assert_eq!(output.content(), content);
    }

    #[rstest]
    #[case::the_answers_model_counts_more(Some("wide"), "narrow", Some(6))]
    #[case::the_requests_model_counts_more(Some("narrow"), "wide", Some(6))]
    #[case::an_answer_that_names_no_model(None, "narrow", Some(3))]
    fn the_larger_count_of_the_two_models_is_billed(
        #[case] response_model: Option<&str>,
        #[case] request_model: &str,
        #[case] tokens: Option<u64>,
    ) {
        let output = output(&[], &["abcdef"], &[]);

        assert_eq!(
            output.tokens(&ByModel, response_model, request_model),
            tokens
        );
    }

    #[rstest]
    #[case::no_content(output(&[], &[], &[]), Some(0))]
    #[case::a_thinking_block(output(&[(Some(0), json!({"type": "thinking"}))], &["ab"], &[]), None)]
    #[case::a_server_tool_call(
        output(&[(Some(0), json!({"type": "server_tool_use", "id": "srvtoolu_1"}))], &["ab"], &[]),
        None
    )]
    fn output_with_nothing_to_count_bills_none_and_output_counted_elsewhere_is_left_unpriced(
        #[case] output: Output,
        #[case] tokens: Option<u64>,
    ) {
        assert_eq!(output.tokens(&ByModel, Some("wide"), "wide"), tokens);
    }
}
