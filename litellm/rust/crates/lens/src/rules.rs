use std::sync::LazyLock;

use aho_corasick::{AhoCorasick, MatchKind};

use crate::{Classifier, Label, Signals, Task};

const USER_WEIGHT: u32 = 4;
const TOOL_CALL_WEIGHT: u32 = 2;
const TOOL_RESULT_WEIGHT: u32 = 1;
const EDIT_TOOL_WEIGHT: u32 = 3;
const LARGE_REQUEST_BYTES: usize = 48 * 1024;

const PRIORITY: [Task; 10] = [
    Task::Incident,
    Task::Debugging,
    Task::Testing,
    Task::CodeReview,
    Task::Infra,
    Task::Data,
    Task::Refactor,
    Task::Docs,
    Task::Research,
    Task::Feature,
];

const EDIT_TOOL_HINTS: [&str; 7] = [
    "edit",
    "write",
    "patch",
    "str_replace",
    "create",
    "insert",
    "notebook",
];

#[derive(Clone, Copy)]
enum Edge {
    Word,
    Prefix,
    TypeNameSuffix,
}

use Edge::{Prefix, TypeNameSuffix, Word};

const KEYWORDS: &[(&str, Task, Edge)] = &[
    ("implement", Task::Feature, Prefix),
    ("add", Task::Feature, Word),
    ("adding", Task::Feature, Word),
    ("build", Task::Feature, Word),
    ("create", Task::Feature, Word),
    ("new feature", Task::Feature, Word),
    ("support for", Task::Feature, Word),
    ("traceback", Task::Debugging, Word),
    ("stack trace", Task::Debugging, Word),
    ("stacktrace", Task::Debugging, Word),
    ("failed", Task::Debugging, Word),
    ("panicked at", Task::Debugging, Word),
    ("segfault", Task::Debugging, Word),
    ("segmentation fault", Task::Debugging, Word),
    ("bug", Task::Debugging, Word),
    ("debug", Task::Debugging, Prefix),
    ("fix", Task::Debugging, Word),
    ("fixes", Task::Debugging, Word),
    ("fixing", Task::Debugging, Word),
    ("not working", Task::Debugging, Word),
    ("Error", Task::Debugging, TypeNameSuffix),
    ("Exception", Task::Debugging, TypeNameSuffix),
    ("prod", Task::Incident, Word),
    ("outage", Task::Incident, Word),
    ("sev", Task::Incident, Word),
    ("sev0", Task::Incident, Word),
    ("sev1", Task::Incident, Word),
    ("sev2", Task::Incident, Word),
    ("rollback", Task::Incident, Word),
    ("roll back", Task::Incident, Word),
    ("datadog", Task::Incident, Word),
    ("pagerduty", Task::Incident, Word),
    ("oncall", Task::Incident, Word),
    ("on-call", Task::Incident, Word),
    ("incident", Task::Incident, Prefix),
    ("postmortem", Task::Incident, Word),
    ("review", Task::CodeReview, Prefix),
    ("gh pr", Task::CodeReview, Word),
    ("pull request", Task::CodeReview, Word),
    ("git diff", Task::CodeReview, Word),
    ("lgtm", Task::CodeReview, Word),
    ("pytest", Task::Testing, Word),
    ("jest", Task::Testing, Word),
    ("vitest", Task::Testing, Word),
    ("mocha", Task::Testing, Word),
    ("cargo test", Task::Testing, Word),
    ("cargo nextest", Task::Testing, Word),
    ("go test", Task::Testing, Word),
    ("npm test", Task::Testing, Word),
    ("npm run test", Task::Testing, Word),
    ("yarn test", Task::Testing, Word),
    ("pnpm test", Task::Testing, Word),
    ("unittest", Task::Testing, Word),
    ("rspec", Task::Testing, Word),
    ("phpunit", Task::Testing, Word),
    ("test suite", Task::Testing, Word),
    ("unit test", Task::Testing, Prefix),
    ("write test", Task::Testing, Prefix),
    ("refactor", Task::Refactor, Prefix),
    ("migrate", Task::Refactor, Word),
    ("migration", Task::Refactor, Prefix),
    ("rename", Task::Refactor, Word),
    ("upgrade", Task::Refactor, Word),
    ("cleanup", Task::Refactor, Word),
    ("clean up", Task::Refactor, Word),
    ("deprecat", Task::Refactor, Prefix),
    ("terraform", Task::Infra, Word),
    ("kubectl", Task::Infra, Word),
    ("helm", Task::Infra, Word),
    ("docker", Task::Infra, Prefix),
    ("kubernetes", Task::Infra, Word),
    ("k8s", Task::Infra, Word),
    ("github/workflows", Task::Infra, Word),
    ("gitlab-ci", Task::Infra, Word),
    ("ci.yml", Task::Infra, Word),
    ("ci.yaml", Task::Infra, Word),
    ("ansible", Task::Infra, Word),
    ("cloudformation", Task::Infra, Word),
    ("explain", Task::Research, Word),
    ("how does", Task::Research, Word),
    ("how do i", Task::Research, Word),
    ("how do we", Task::Research, Word),
    ("what is", Task::Research, Word),
    ("why does", Task::Research, Word),
    ("walk me through", Task::Research, Word),
    ("sql", Task::Data, Word),
    ("dbt", Task::Data, Word),
    ("notebook", Task::Data, Prefix),
    ("ipynb", Task::Data, Word),
    ("pandas", Task::Data, Word),
    ("dataframe", Task::Data, Prefix),
    ("data warehouse", Task::Data, Word),
    ("docs", Task::Docs, Word),
    ("documentation", Task::Docs, Word),
    ("readme", Task::Docs, Word),
    ("release notes", Task::Docs, Word),
    ("changelog", Task::Docs, Word),
    ("docstring", Task::Docs, Prefix),
    ("ticket reply", Task::Docs, Word),
    ("reply to the ticket", Task::Docs, Word),
];

static MATCHER: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasick::builder()
        .ascii_case_insensitive(true)
        .match_kind(MatchKind::LeftmostLongest)
        .build(KEYWORDS.iter().map(|&(keyword, _, _)| keyword))
        .expect("lens keywords compile")
});

fn is_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn starts_word(text: &[u8], start: usize) -> bool {
    start == 0 || !is_word(text[start - 1])
}

fn ends_word(text: &[u8], end: usize) -> bool {
    end == text.len() || !is_word(text[end])
}

impl Edge {
    fn accepts(self, keyword: &str, text: &[u8], start: usize, end: usize) -> bool {
        match self {
            Word => starts_word(text, start) && ends_word(text, end),
            Prefix => starts_word(text, start),
            TypeNameSuffix => {
                let name_start = text[..start]
                    .iter()
                    .rposition(|byte| !byte.is_ascii_alphabetic())
                    .map_or(0, |at| at + 1);
                &text[start..end] == keyword.as_bytes()
                    && name_start < start
                    && text[name_start].is_ascii_uppercase()
                    && starts_word(text, name_start)
                    && ends_word(text, end)
            }
        }
    }
}

fn bit(task: Task) -> u16 {
    1 << task as u16
}

fn tasks_in(text: &str) -> u16 {
    let bytes = text.as_bytes();
    MATCHER
        .find_iter(text)
        .map(|found| (KEYWORDS[found.pattern()], found))
        .filter(|((keyword, _, edge), found)| {
            edge.accepts(keyword, bytes, found.start(), found.end())
        })
        .fold(0, |mask, ((_, task, _), _)| mask | bit(task))
}

fn contains_ignore_case(haystack: &str, needle: &str) -> bool {
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle.as_bytes()))
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Rules;

impl Classifier for Rules {
    fn classify(&self, signals: &Signals<'_>) -> Option<Label> {
        let mut scores = [0_u32; 10];
        let mut add = |mask: u16, weight: u32| {
            PRIORITY
                .iter()
                .filter(|&&task| mask & bit(task) != 0)
                .for_each(|&task| scores[task as usize] += weight);
        };
        if let Some(text) = signals.user_text {
            add(tasks_in(text), USER_WEIGHT);
        }
        signals
            .tool_names
            .iter()
            .chain(&signals.tool_arguments)
            .for_each(|text| add(tasks_in(text), TOOL_CALL_WEIGHT));
        let error_results = signals
            .tool_results
            .iter()
            .map(|text| tasks_in(text))
            .inspect(|&mask| add(mask, TOOL_RESULT_WEIGHT))
            .filter(|&mask| mask & bit(Task::Debugging) != 0)
            .count();

        let edits = signals.tool_names.iter().any(|name| {
            EDIT_TOOL_HINTS
                .iter()
                .any(|hint| contains_ignore_case(name, hint))
        });
        if edits {
            scores[Task::Feature as usize] += EDIT_TOOL_WEIGHT;
            scores[Task::Research as usize] = 0;
        }

        let task = PRIORITY
            .iter()
            .rev()
            .copied()
            .max_by_key(|&task| scores[task as usize])
            .filter(|&task| scores[task as usize] > 0)?;
        Some(Label {
            task,
            difficulty: difficulty(signals, error_results),
        })
    }
}

fn difficulty(signals: &Signals<'_>, error_results: usize) -> u8 {
    let calls = signals.tool_names.len();
    let errors = error_results.max(signals.flagged_tool_errors);
    let steps = [
        calls >= 5,
        calls >= 20,
        errors >= 3,
        signals.text_bytes >= LARGE_REQUEST_BYTES,
    ];
    1 + steps.iter().filter(|&&step| step).count() as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::label;
    use rstest::rstest;
    use serde_json::{Value, json};

    fn user(text: &str) -> Value {
        json!({"messages": [{"role": "user", "content": text}]})
    }

    fn agent(prompt: &str, command: &str, output: &str) -> Value {
        json!({"messages": [
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "Bash", "input": {"command": command}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": output}]},
        ]})
    }

    #[rstest]
    #[case::feature(
        user("Implement a CSV export button on the billing page"),
        Task::Feature
    )]
    #[case::debugging(
        user("Getting KeyError: 'user_id' with this traceback, why?"),
        Task::Debugging
    )]
    #[case::incident(user("prod is down, rollback the last deploy"), Task::Incident)]
    #[case::code_review(user("review this PR and run gh pr diff 42"), Task::CodeReview)]
    #[case::testing(
        agent("make the suite green", "pytest tests/unit -x", "3 passed"),
        Task::Testing
    )]
    #[case::refactor(
        user("Refactor the auth module and rename the helpers"),
        Task::Refactor
    )]
    #[case::infra(
        agent("bump the node pool size", "terraform plan", "Plan: 1 to change"),
        Task::Infra
    )]
    #[case::research(user("Explain how the router picks a deployment"), Task::Research)]
    #[case::data(user("write a SQL query for weekly active users per team"), Task::Data)]
    #[case::docs(user("update the README and the release notes"), Task::Docs)]
    #[case::tracebacks_in_results_outweigh_a_vague_prompt(
        agent(
            "continue",
            "python app.py",
            "Traceback (most recent call last):\nValueError: bad"
        ),
        Task::Debugging
    )]
    #[case::infra_beats_feature_on_a_tie(user("add an s3 bucket in terraform"), Task::Infra)]
    fn labels_the_task(#[case] request: Value, #[case] expected: Task) {
        assert_eq!(label(&request).map(|label| label.task), Some(expected));
    }

    #[rstest]
    fn editing_tools_turn_a_question_into_feature_work() {
        let request = json!({"messages": [
            {"role": "user", "content": "how does the cache work? then make it configurable"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "str_replace_editor", "arguments": "{}"}}
            ]},
        ]});
        assert_eq!(label(&request).map(|label| label.task), Some(Task::Feature));
    }

    #[rstest]
    #[case::no_signal(user("hello there"))]
    #[case::no_messages(json!({"prompt": "fix the bug"}))]
    fn declines_without_signal(#[case] request: Value) {
        assert_eq!(label(&request), None);
    }

    fn session(calls: usize, failing: usize) -> Value {
        let turns = (0..calls).flat_map(|turn| {
            let output = if turn < failing { "FAILED tests/test_app.py" } else { "ok" };
            [
                json!({"role": "assistant", "content": [{"type": "tool_use", "id": turn.to_string(), "name": "Bash", "input": {"command": "pytest"}}]}),
                json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": turn.to_string(), "content": output}]}),
            ]
        });
        json!({"messages": std::iter::once(json!({"role": "user", "content": "run pytest"})).chain(turns).collect::<Vec<_>>()})
    }

    #[rstest]
    #[case::single_question(session(0, 0), 1)]
    #[case::a_few_tool_calls(session(5, 0), 2)]
    #[case::error_loop(session(5, 3), 3)]
    #[case::long_error_loop(session(20, 3), 4)]
    fn difficulty_grows_with_tool_calls_and_error_loops(
        #[case] request: Value,
        #[case] expected: u8,
    ) {
        assert_eq!(
            label(&request).map(|label| label.difficulty),
            Some(expected)
        );
    }

    #[rstest]
    fn large_requests_are_harder() {
        let small = label(&user("refactor this file")).unwrap().difficulty;
        let large = label(&user(&format!(
            "refactor this file {}",
            "x ".repeat(LARGE_REQUEST_BYTES)
        )))
        .unwrap()
        .difficulty;
        assert_eq!(large, small + 1);
    }
}
