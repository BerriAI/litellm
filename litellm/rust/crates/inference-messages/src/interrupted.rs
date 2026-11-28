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

/// The most bytes of output a stream keeps for a recount. A stream that keeps more counts what it kept and drops it,
/// keeping only the running count. It sits above the longest answer an Anthropic model generates (128k output tokens,
/// about 512 KiB of text), so a normal stream is counted whole, as main counts it
const RETAINED_BYTES: usize = 1 << 20;

/// Counts the output text of an interrupted stream under a model, as main's `token_counter`
/// picks a tokenizer for it. `None` when the text cannot be counted.
pub trait OutputCount: Send + Sync {
    fn count(&self, model: &str, text: &str) -> Option<u64>;
}

/// The counter and the two models main counts an interrupted stream's output under
pub(crate) struct Recount<'a> {
    pub(crate) counter: &'a dyn OutputCount,
    pub(crate) response_model: Option<&'a str>,
    pub(crate) request_model: &'a str,
}

/// Output tokens counted under the answer's model and under the request's model
#[derive(Default, Clone, Copy)]
struct Counted {
    response: u64,
    request: u64,
}

impl Recount<'_> {
    fn count(&self, content: &str) -> Counted {
        if content.is_empty() {
            return Counted::default();
        }
        let count = |model: &str| self.counter.count(model, content).unwrap_or(0);
        Counted {
            response: count(self.response_model.unwrap_or_default()),
            request: count(self.request_model),
        }
    }
}

impl std::ops::Add for Counted {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            response: self.response + other.response,
            request: self.request + other.request,
        }
    }
}

/// A tool call a stream began, its input as far as the stream sent it.
struct ToolCall {
    index: Option<u64>,
    id: String,
    name: String,
    arguments: String,
}

impl ToolCall {
    fn size(&self) -> usize {
        std::mem::size_of::<Self>() + self.id.len() + self.name.len() + self.arguments.len()
    }

    fn content(&self) -> String {
        json!({
            "function": {"arguments": self.arguments, "name": self.name},
            "id": self.id,
            "type": "function",
        })
        .to_string()
    }
}

/// The output a stream sent so far, as main assembles it, kept up to [`RETAINED_BYTES`]. Past that, the text up to
/// its last whitespace and every tool call are counted and dropped, and the open tool call keeps only its index. The
/// split before whitespace matches where main's tokenizers split words, so the counts of the parts add up to the
/// count of the whole but for a few tokens. Each tool call counted this way counts its JSON wrapper again, so the
/// running count errs high, never low
#[derive(Default)]
pub(crate) struct Output {
    text: String,
    tools: Vec<ToolCall>,
    retained: usize,
    counted: Counted,
    /// A block began that main assembles in a way this port does not count.
    uncounted: bool,
}

impl Output {
    pub(crate) fn start_block(&mut self, index: Option<u64>, block: &Value, recount: &Recount) {
        let field = |name: &str| {
            block
                .get(name)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        match block.get("type").and_then(Value::as_str) {
            Some("text") => self.text(&field("text"), recount),
            Some("tool_use") => {
                let tool = ToolCall {
                    index,
                    id: field("id"),
                    name: field("name"),
                    arguments: String::new(),
                };
                self.retained += tool.size();
                self.tools.push(tool);
                self.bound(recount);
            }
            _ => {
                *self = Self {
                    uncounted: true,
                    ..Self::default()
                }
            }
        }
    }

    pub(crate) fn text(&mut self, text: &str, recount: &Recount) {
        if self.uncounted {
            return;
        }
        self.text.push_str(text);
        self.retained += text.len();
        self.bound(recount);
    }

    pub(crate) fn tool_input(&mut self, index: Option<u64>, partial_json: &str, recount: &Recount) {
        if let Some(tool) = self.tools.iter_mut().rev().find(|tool| tool.index == index) {
            tool.arguments.push_str(partial_json);
            self.retained += partial_json.len();
            self.bound(recount);
        }
    }

    fn bound(&mut self, recount: &Recount) {
        if self.retained <= RETAINED_BYTES {
            return;
        }
        let split = self
            .text
            .rfind(char::is_whitespace)
            .filter(|&at| at > 0)
            .unwrap_or(self.text.len());
        let text = self.text.split_off(split);
        let head = std::mem::replace(&mut self.text, text);
        let tools: String = self.tools.iter().map(ToolCall::content).collect();
        self.counted = self.counted + recount.count(&head) + recount.count(&tools);
        self.tools = self
            .tools
            .pop()
            .map(|tool| ToolCall {
                index: tool.index,
                id: String::new(),
                name: String::new(),
                arguments: String::new(),
            })
            .into_iter()
            .collect();
        self.retained = self.text.len() + self.tools.iter().map(ToolCall::size).sum::<usize>();
    }

    fn content(&self) -> String {
        std::iter::once(self.text.clone())
            .chain(self.tools.iter().map(ToolCall::content))
            .collect()
    }

    /// The output tokens main bills for this output, `None` for output it counts another way.
    pub(crate) fn tokens(&self, recount: &Recount) -> Option<u64> {
        if self.uncounted {
            return None;
        }
        let counted = self.counted + recount.count(&self.content());
        Some(counted.response.max(counted.request))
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

    /// Counts one token per run of characters between whitespace, so a count split inside a word
    /// counts that word twice.
    struct ByWord;

    impl OutputCount for ByWord {
        fn count(&self, _model: &str, text: &str) -> Option<u64> {
            Some(text.split_whitespace().count() as u64)
        }
    }

    fn recount<'a>(
        counter: &'a dyn OutputCount,
        response_model: Option<&'a str>,
        request_model: &'a str,
    ) -> Recount<'a> {
        Recount {
            counter,
            response_model,
            request_model,
        }
    }

    fn output_counted_by(
        counter: &dyn OutputCount,
        blocks: &[(Option<u64>, Value)],
        text: &[&str],
        input: &[(u64, &str)],
    ) -> Output {
        let recount = recount(counter, Some("wide"), "wide");
        let mut output = Output::default();
        blocks
            .iter()
            .for_each(|(index, block)| output.start_block(*index, block, &recount));
        text.iter().for_each(|text| output.text(text, &recount));
        input
            .iter()
            .for_each(|(index, partial)| output.tool_input(Some(*index), partial, &recount));
        output
    }

    fn output(blocks: &[(Option<u64>, Value)], text: &[&str], input: &[(u64, &str)]) -> Output {
        output_counted_by(&ByModel, blocks, text, input)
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
            output.tokens(&recount(&ByModel, response_model, request_model)),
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
        assert_eq!(
            output.tokens(&recount(&ByModel, Some("wide"), "wide")),
            tokens
        );
    }

    const WORDS: &str = "it lorem ipsum dolor sit amet, consectetur adipiscing el";
    const ARGUMENTS: &str = "{\"path\": \"a\\b\", \"line\": 1}, ";

    fn three_times_the_bound(fragment: &str) -> Vec<&str> {
        std::iter::repeat_n(fragment, 3 * RETAINED_BYTES / fragment.len()).collect()
    }

    fn text_block() -> Vec<(Option<u64>, Value)> {
        vec![(Some(0), json!({"type": "text", "text": ""}))]
    }

    fn tool_block() -> Vec<(Option<u64>, Value)> {
        vec![(
            Some(0),
            json!({"type": "tool_use", "id": "toolu_1", "name": "edit", "input": {}}),
        )]
    }

    /// Output past the bound is counted in parts as it goes. Text splits before whitespace, so a
    /// count by words adds up exactly. A tool call counts its JSON wrapper once per part, so its
    /// count errs high, by at most a thousandth
    #[rstest]
    #[case::text_split_between_words(
        output_counted_by(&ByWord, &text_block(), &three_times_the_bound(WORDS), &[]),
        &ByWord,
        Output {
            text: three_times_the_bound(WORDS).concat(),
            ..Output::default()
        },
        0
    )]
    #[case::a_tool_calls_input(
        output_counted_by(
            &ByModel,
            &tool_block(),
            &[],
            &three_times_the_bound(ARGUMENTS).into_iter().map(|partial| (0, partial)).collect::<Vec<_>>(),
        ),
        &ByModel,
        Output {
            tools: vec![ToolCall {
                index: Some(0),
                id: "toolu_1".into(),
                name: "edit".into(),
                arguments: three_times_the_bound(ARGUMENTS).concat(),
            }],
            ..Output::default()
        },
        1
    )]
    fn output_past_the_bound_is_kept_within_it_and_still_counted(
        #[case] bounded: Output,
        #[case] counter: &dyn OutputCount,
        #[case] whole: Output,
        #[case] excess_per_thousand: u64,
    ) {
        let recount = recount(counter, Some("wide"), "wide");
        let billed = bounded.tokens(&recount).unwrap();
        let counted = whole.tokens(&recount).unwrap();

        assert!(
            bounded.retained <= RETAINED_BYTES,
            "kept {} bytes",
            bounded.retained
        );
        assert!(
            (counted..=counted + counted * excess_per_thousand / 1000).contains(&billed),
            "billed {billed} for output counted whole as {counted}"
        );
    }

    #[rstest]
    fn a_block_counted_elsewhere_drops_what_was_kept() {
        let recount = recount(&ByModel, Some("wide"), "wide");
        let mut output = output(&text_block(), &[WORDS; 1000], &[]);

        output.start_block(Some(1), &json!({"type": "thinking"}), &recount);

        assert_eq!((output.retained, output.text.len()), (0, 0));
    }
}
