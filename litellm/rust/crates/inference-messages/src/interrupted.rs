//! The output a stream bills when it ends before its final `message_delta`, because its client
//! dropped it or its provider cut it short. Such a stream reports only `message_start`'s
//! placeholder output, so Python assembles the answer it read and counts the output with a
//! tokenizer: `calculate_usage` counts the assembled content under the model the answer names and
//! adds its thinking counted under no model (`count_reasoning_tokens`), and
//! `_recover_interrupted_stream_output_tokens` recounts the content alone under the model the
//! request sent and keeps the larger. The content is the text of every text block, then each
//! server tool call whose block stopped, then each client tool call, every call as the JSON of the
//! chat tool call it assembles into (`get_content_from_model_response`).
//!
//! Python counts nothing of a redacted thinking block, a server tool's result or an MCP block. An
//! answer with a block this port does not know is left unpriced, for the host to price.

use litellm_python_compat::json::{dumps, from_json};
use serde_json::{Value, json};

/// The most bytes of output a stream keeps for a recount. A stream that keeps more counts what it kept and drops it,
/// keeping only the running count. It sits above the longest answer an Anthropic model generates (128k output tokens,
/// about 512 KiB of text), so a normal stream is counted whole, as Python counts it
const RETAINED_BYTES: usize = 1 << 20;

/// The blocks Python assembles into nothing it counts
const COUNTED_AS_NOTHING: [&str; 9] = [
    "redacted_thinking",
    "web_search_tool_result",
    "web_fetch_tool_result",
    "code_execution_tool_result",
    "bash_code_execution_tool_result",
    "text_editor_code_execution_tool_result",
    "tool_search_tool_result",
    "mcp_tool_use",
    "mcp_tool_result",
];

/// Counts the output text of an interrupted stream under a model, as Python's `token_counter`
/// picks a tokenizer for it, an empty model standing for none. `None` when the text cannot be
/// counted.
pub trait OutputCount: Send + Sync {
    fn count(&self, model: &str, text: &str) -> Option<u64>;
}

/// The counter and the two models Python counts an interrupted stream's output under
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

    /// Thinking counts under no model, and only toward the count under the answer's model, since the recount under
    /// the request's model reads the content alone
    fn count_thinking(&self, thinking: &str) -> Counted {
        if thinking.is_empty() {
            return Counted::default();
        }
        Counted {
            response: self.counter.count("", thinking).unwrap_or(0),
            request: 0,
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

/// Who runs a tool call
#[derive(Clone, Debug, PartialEq)]
enum Runner {
    /// The client (`tool_use`). Python counts its call as far as the stream sent it
    Client,
    /// The provider (`server_tool_use`). Python counts its call only once its block stopped, and takes its input from
    /// the start block, as Python's `json.dumps` writes it, when no delta sent any
    Provider { start_input: String, stopped: bool },
}

/// A tool call a stream began, its input as far as the stream sent it.
#[derive(Debug, PartialEq)]
struct ToolCall {
    index: Option<u64>,
    id: String,
    name: String,
    arguments: String,
    runner: Runner,
}

impl ToolCall {
    fn size(&self) -> usize {
        let start_input = match &self.runner {
            Runner::Client => 0,
            Runner::Provider { start_input, .. } => start_input.len(),
        };
        std::mem::size_of::<Self>()
            + self.id.len()
            + self.name.len()
            + self.arguments.len()
            + start_input
    }

    fn by_provider(&self) -> bool {
        matches!(self.runner, Runner::Provider { .. })
    }

    fn open(&self) -> bool {
        matches!(self.runner, Runner::Provider { stopped: false, .. })
    }

    fn content(&self) -> String {
        let arguments = match &self.runner {
            Runner::Provider { start_input, .. } if self.arguments.is_empty() => start_input,
            _ => &self.arguments,
        };
        json!({
            "function": {"arguments": arguments, "name": self.name},
            "id": self.id,
            "type": "function",
        })
        .to_string()
    }

    /// The call with what was counted of it dropped, keeping what tells its later input apart
    fn rest(&self) -> Self {
        Self {
            index: self.index,
            id: String::new(),
            name: String::new(),
            arguments: String::new(),
            runner: match &self.runner {
                Runner::Client => Runner::Client,
                Runner::Provider { stopped, .. } => Runner::Provider {
                    start_input: String::new(),
                    stopped: *stopped,
                },
            },
        }
    }
}

/// Splits `text` before its last whitespace and returns the part before it
fn head_before_last_whitespace(text: &mut String) -> String {
    let split = text
        .rfind(char::is_whitespace)
        .filter(|&at| at > 0)
        .unwrap_or(text.len());
    let rest = text.split_off(split);
    std::mem::replace(text, rest)
}

/// The output a stream sent so far, as Python assembles it, kept up to [`RETAINED_BYTES`]. Past that, the text and the
/// thinking up to their last whitespace and every tool call are counted and dropped, and the open client tool call
/// and each open server tool call keep only what tells their later input apart. The split before whitespace matches
/// where Python's tokenizers split words, so the counts of the parts add up to the count of the whole but for a few
/// tokens. Each tool call counted this way counts its JSON wrapper again, and an open server tool call is counted
/// even if its block never stops, so the running count errs high, never low
#[derive(Default)]
pub(crate) struct Output {
    text: String,
    thinking: String,
    tools: Vec<ToolCall>,
    retained: usize,
    counted: Counted,
    /// A block began that Python assembles in a way this port does not count.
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
        let call = |runner: Runner| ToolCall {
            index,
            id: field("id"),
            name: field("name"),
            arguments: String::new(),
            runner,
        };
        match block.get("type").and_then(Value::as_str) {
            Some("text") => self.text(&field("text"), recount),
            Some("thinking") => self.thinking(&field("thinking"), recount),
            Some("tool_use") => self.begin(call(Runner::Client), recount),
            Some("server_tool_use") => {
                let start_input = block
                    .get("input")
                    .and_then(|input| dumps(&from_json(input.clone())).ok())
                    .unwrap_or_default();
                self.begin(
                    call(Runner::Provider {
                        start_input,
                        stopped: false,
                    }),
                    recount,
                );
            }
            Some(kind) if COUNTED_AS_NOTHING.contains(&kind) => {}
            _ => {
                *self = Self {
                    uncounted: true,
                    ..Self::default()
                }
            }
        }
    }

    fn begin(&mut self, tool: ToolCall, recount: &Recount) {
        if self.uncounted {
            return;
        }
        self.retained += tool.size();
        self.tools.push(tool);
        self.trim_to_budget(recount);
    }

    pub(crate) fn text(&mut self, text: &str, recount: &Recount) {
        if self.uncounted {
            return;
        }
        self.text.push_str(text);
        self.retained += text.len();
        self.trim_to_budget(recount);
    }

    pub(crate) fn thinking(&mut self, thinking: &str, recount: &Recount) {
        if self.uncounted {
            return;
        }
        self.thinking.push_str(thinking);
        self.retained += thinking.len();
        self.trim_to_budget(recount);
    }

    pub(crate) fn tool_input(&mut self, index: Option<u64>, partial_json: &str, recount: &Recount) {
        if let Some(tool) = self.tools.iter_mut().rev().find(|tool| tool.index == index) {
            tool.arguments.push_str(partial_json);
            self.retained += partial_json.len();
            self.trim_to_budget(recount);
        }
    }

    pub(crate) fn stop_block(&mut self, index: Option<u64>) {
        if let Some(Runner::Provider { stopped, .. }) = self
            .tools
            .iter_mut()
            .rev()
            .find(|tool| tool.index == index)
            .map(|tool| &mut tool.runner)
        {
            *stopped = true;
        }
    }

    fn trim_to_budget(&mut self, recount: &Recount) {
        if self.retained <= RETAINED_BYTES {
            return;
        }
        let text = head_before_last_whitespace(&mut self.text);
        let thinking = head_before_last_whitespace(&mut self.thinking);
        let tools = self.calls(|_| true);
        self.counted = self.counted
            + recount.count(&text)
            + recount.count(&tools)
            + recount.count_thinking(&thinking);
        let open_client = self.tools.iter().rposition(|tool| !tool.by_provider());
        self.tools = self
            .tools
            .iter()
            .enumerate()
            .filter(|(at, tool)| tool.open() || Some(*at) == open_client)
            .map(|(_, tool)| tool.rest())
            .collect();
        self.retained = self.text.len()
            + self.thinking.len()
            + self.tools.iter().map(ToolCall::size).sum::<usize>();
    }

    /// The tool calls `counts` picks, server calls first, each as the JSON Python counts
    fn calls(&self, counts: impl Fn(&ToolCall) -> bool) -> String {
        let (by_provider, by_client): (Vec<&ToolCall>, Vec<&ToolCall>) = self
            .tools
            .iter()
            .filter(|tool| counts(tool))
            .partition(|tool| tool.by_provider());
        by_provider
            .into_iter()
            .chain(by_client)
            .map(ToolCall::content)
            .collect()
    }

    fn content(&self) -> String {
        format!("{}{}", self.text, self.calls(|tool| !tool.open()))
    }

    /// The output tokens Python bills for this output, `None` for output it counts another way.
    pub(crate) fn tokens(&self, recount: &Recount) -> Option<u64> {
        if self.uncounted {
            return None;
        }
        let counted =
            self.counted + recount.count(&self.content()) + recount.count_thinking(&self.thinking);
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

    /// One event of a stream, as the meter hands it to [`Output`]
    enum Event {
        Start(u64, Value),
        Text(&'static str),
        Thinking(&'static str),
        Input(u64, &'static str),
        Stop(u64),
    }

    fn read(events: Vec<Event>) -> Output {
        read_by(&ByModel, events)
    }

    fn read_by(counter: &dyn OutputCount, events: Vec<Event>) -> Output {
        let recount = recount(counter, Some("wide"), "wide");
        let mut output = Output::default();
        events.into_iter().for_each(|event| match event {
            Event::Start(index, block) => output.start_block(Some(index), &block, &recount),
            Event::Text(text) => output.text(text, &recount),
            Event::Thinking(thinking) => output.thinking(thinking, &recount),
            Event::Input(index, partial) => output.tool_input(Some(index), partial, &recount),
            Event::Stop(index) => output.stop_block(Some(index)),
        });
        output
    }

    fn web_search(input: Value) -> Event {
        Event::Start(
            0,
            json!({"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": input}),
        )
    }

    /// The content Python's `get_content_from_model_response` assembled from the same events on 2026-11-29 (Python at
    /// bec9523a8b1, `AnthropicPassthroughLoggingHandler._build_streaming_response_for_logging`)
    #[rstest]
    #[case::a_server_tool_call_once_its_block_stopped(
        vec![web_search(json!({})), Event::Input(0, "{\"query\":"), Event::Input(0, " \"b\"}"), Event::Stop(0)],
        r#"{"function":{"arguments":"{\"query\": \"b\"}","name":"web_search"},"id":"srvtoolu_1","type":"function"}"#
    )]
    #[case::no_server_tool_call_whose_block_never_stopped(
        vec![web_search(json!({})), Event::Input(0, "{\"query\": \"b\"}")],
        ""
    )]
    #[case::a_server_tool_calls_start_input_as_python_dumps_it_when_no_delta_came(
        vec![web_search(json!({"query": "caf\u{e9}"})), Event::Stop(0)],
        r#"{"function":{"arguments":"{\"query\": \"caf\\u00e9\"}","name":"web_search"},"id":"srvtoolu_1","type":"function"}"#
    )]
    #[case::the_text_then_server_tool_calls_then_client_tool_calls(
        vec![
            web_search(json!({})),
            Event::Input(0, "{}"),
            Event::Stop(0),
            Event::Start(1, json!({"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []})),
            Event::Stop(1),
            Event::Start(2, json!({"type": "tool_use", "id": "toolu_1", "name": "get", "input": {}})),
            Event::Input(2, "{\"a\": 1"),
            Event::Start(3, json!({"type": "text", "text": ""})),
            Event::Text("hi"),
        ],
        concat!(
            "hi",
            r#"{"function":{"arguments":"{}","name":"web_search"},"id":"srvtoolu_1","type":"function"}"#,
            r#"{"function":{"arguments":"{\"a\": 1","name":"get"},"id":"toolu_1","type":"function"}"#,
        )
    )]
    #[case::nothing_of_redacted_thinking_a_server_tools_result_or_an_mcp_call(
        vec![
            Event::Start(0, json!({"type": "redacted_thinking", "data": "EmwKAhgB"})),
            Event::Start(1, json!({"type": "code_execution_tool_result", "tool_use_id": "srvtoolu_1", "content": {}})),
            Event::Start(2, json!({"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "echo", "input": {}})),
            Event::Input(2, "{\"a\": 1}"),
            Event::Start(3, json!({"type": "text", "text": ""})),
            Event::Text("hi"),
        ],
        "hi"
    )]
    fn the_counted_content_is_what_main_assembles(
        #[case] events: Vec<Event>,
        #[case] content: &str,
    ) {
        assert_eq!(read(events).content(), content);
    }

    /// Python counts thinking under no model, so here at one token per two characters, and adds it to the count
    /// under the answer's model only
    #[rstest]
    #[case::thinking_alone(Some("wide"), "wide", "", "abcdef", Some(3))]
    #[case::thinking_added_to_the_answers_count(
        Some("narrow"),
        "wide",
        "abcdef",
        "abcdefgh",
        Some(7)
    )]
    #[case::the_requests_count_of_the_text_wins_over_less(
        Some("narrow"),
        "wide",
        "abcdefgh",
        "ab",
        Some(8)
    )]
    fn thinking_counts_under_no_model_toward_the_answers_count(
        #[case] response_model: Option<&str>,
        #[case] request_model: &str,
        #[case] text: &str,
        #[case] thinking: &str,
        #[case] tokens: Option<u64>,
    ) {
        let recount = recount(&ByModel, response_model, request_model);
        let mut output = Output::default();
        output.text(text, &recount);
        output.thinking(thinking, &recount);

        assert_eq!(output.tokens(&recount), tokens);
    }

    #[rstest]
    #[case::no_content(output(&[], &[], &[]), Some(0))]
    #[case::a_block_this_port_does_not_know(
        output(&[(Some(0), json!({"type": "a_block_not_yet_known"}))], &["ab"], &[]),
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
                runner: Runner::Client,
            }],
            ..Output::default()
        },
        1
    )]
    #[case::thinking_split_between_words(
        read_by(&ByWord, three_times_the_bound(WORDS).into_iter().map(Event::Thinking).collect()),
        &ByWord,
        Output {
            thinking: three_times_the_bound(WORDS).concat(),
            ..Output::default()
        },
        0
    )]
    #[case::a_server_tool_calls_input(
        read(
            std::iter::once(web_search(json!({})))
                .chain(three_times_the_bound(ARGUMENTS).into_iter().map(|partial| Event::Input(0, partial)))
                .chain([Event::Stop(0)])
                .collect()
        ),
        &ByModel,
        Output {
            tools: vec![ToolCall {
                index: Some(0),
                id: "srvtoolu_1".into(),
                name: "web_search".into(),
                arguments: three_times_the_bound(ARGUMENTS).concat(),
                runner: Runner::Provider {
                    start_input: "{}".into(),
                    stopped: true,
                },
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

        output.start_block(Some(1), &json!({"type": "a_block_not_yet_known"}), &recount);

        assert_eq!((output.retained, output.text.len()), (0, 0));
    }
}
