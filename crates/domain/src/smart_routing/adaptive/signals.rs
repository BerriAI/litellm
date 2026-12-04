//! Conversation signals of the adaptive router (§8.24.4): what a turn says about how well the
//! previous reply served the user. Each detector looks at the new turn and one remembered earlier
//! message, never at the whole history, so the work per turn is constant.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use regex::{Regex, RegexBuilder};
use serde_json::Value;

/// A conversation with fewer messages than this records no signals: most of them need one full
/// earlier exchange to mean anything.
pub const MIN_MESSAGES_FOR_SIGNALS: usize = 4;
/// Turns that must have happened before a satisfaction signal may credit the model.
pub const MIN_TURNS_FOR_CLEAN_CREDIT: u32 = 3;
/// Two consecutive user messages with a Jaccard similarity strictly between 0 and this are a
/// rephrasing.
pub const MISALIGNMENT_JACCARD: f64 = 0.45;
/// Two consecutive assistant messages at least this similar are near duplicates.
pub const STAGNATION_JACCARD: f64 = 0.50;
/// A tool call whose signature is already in the history this many minus one times is a loop.
pub const LOOP_REPEAT_THRESHOLD: usize = 3;
pub const TOOL_CALL_HISTORY_MAX: usize = 20;

const EXHAUSTION_STATUSES: [u16; 5] = [408, 413, 429, 503, 504];
const EXHAUSTION_KEYWORDS: [&str; 6] = [
    "context length",
    "context window",
    "token limit",
    "rate limit",
    "too many requests",
    "timeout",
];

/// Which signals fired on a turn; each counts 0 or 1 for a turn, sums when merged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Signals {
    pub misalignment: u32,
    pub stagnation: u32,
    pub disengagement: u32,
    pub satisfaction: u32,
    pub failure: u32,
    pub loop_calls: u32,
    pub exhaustion: u32,
}

impl Signals {
    pub fn any_fired(&self) -> bool {
        *self != Signals::default()
    }

    pub fn merge(&self, other: &Signals) -> Signals {
        Signals {
            misalignment: self.misalignment + other.misalignment,
            stagnation: self.stagnation + other.stagnation,
            disengagement: self.disengagement + other.disengagement,
            satisfaction: self.satisfaction + other.satisfaction,
            failure: self.failure + other.failure,
            loop_calls: self.loop_calls + other.loop_calls,
            exhaustion: self.exhaustion + other.exhaustion,
        }
    }
}

/// One turn as the caller assembles it from the request and the response.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Turn {
    pub user_content: Option<String>,
    pub assistant_content: Option<String>,
    pub tool_calls: Vec<Value>,
    pub tool_results: Vec<Value>,
    pub response_status: Option<u16>,
}

fn pattern(source: &str) -> Option<Regex> {
    RegexBuilder::new(source)
        .case_insensitive(true)
        .build()
        .ok()
}

static DISENGAGEMENT: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"\b(forget it|never mind|give up|talk to (?:a )?human|cancel)\b",
        r"\b(this (?:isn'?t|is not) working|stop|abort)\b",
        r"\bi'?ll do it (?:myself|manually)\b",
    ]
    .iter()
    .filter_map(|source| pattern(source))
    .collect()
});

static SATISFACTION: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"\b(that worked|that did it|works now|fixed it|solved it|nice)\b",
        r"\b(thanks|thank you|thx|appreciated|appreciate it)\b",
        r"\b(perfect|great|excellent|exactly)\b",
    ]
    .iter()
    .filter_map(|source| pattern(source))
    .collect()
});

/// How many of the built-in disengagement and satisfaction patterns compiled; always 3 and 3.
pub fn compiled_pattern_counts() -> (usize, usize) {
    (DISENGAGEMENT.len(), SATISFACTION.len())
}

fn tokens(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

fn jaccard(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    let union = a.union(b).count();
    if union == 0 {
        return 0.0;
    }
    a.intersection(b).count() as f64 / union as f64
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn some_text(text: Option<&str>) -> Option<&str> {
    text.filter(|text| !text.is_empty())
}

fn misalignment(previous_user: Option<&str>, current_user: Option<&str>) -> bool {
    let (Some(previous), Some(current)) = (some_text(previous_user), some_text(current_user))
    else {
        return false;
    };
    let similarity = jaccard(&tokens(previous), &tokens(current));
    similarity > 0.0 && similarity < MISALIGNMENT_JACCARD
}

fn stagnation(previous_assistant: Option<&str>, current_assistant: Option<&str>) -> bool {
    let (Some(previous), Some(current)) =
        (some_text(previous_assistant), some_text(current_assistant))
    else {
        return false;
    };
    jaccard(&tokens(previous), &tokens(current)) >= STAGNATION_JACCARD
}

fn matches_any(patterns: &[Regex], text: Option<&str>) -> bool {
    some_text(text).is_some_and(|text| patterns.iter().any(|p| p.is_match(text)))
}

/// A tool result explicitly flagged as an error; an empty result is not a failure.
fn failure(tool_results: &[Value]) -> bool {
    tool_results
        .iter()
        .any(|result| result.get("is_error").is_some_and(truthy))
}

fn text_or_json(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn first_truthy<'a>(call: &'a Value, key: &str) -> Option<&'a Value> {
    call.get(key).filter(|value| truthy(value))
}

/// A stable signature of a tool call: its name and its arguments, object arguments with sorted
/// keys.
pub fn signature(call: &Value) -> String {
    let function = call.get("function");
    let name = first_truthy(call, "name")
        .or_else(|| function.and_then(|f| f.get("name")))
        .map(text_or_json)
        .unwrap_or_default();
    let arguments = call
        .get("arguments")
        .or_else(|| function.and_then(|f| f.get("arguments")));
    let rendered = match arguments {
        None => String::new(),
        Some(Value::Object(map)) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            keys.iter()
                .filter_map(|key| {
                    map.get(*key)
                        .map(|value| format!("{key}={}", text_or_json(value)))
                })
                .collect::<Vec<_>>()
                .join(",")
        }
        Some(other) => text_or_json(other),
    };
    format!("{name}({rendered})")
}

fn looping(history: &[String], new_calls: &[Value]) -> bool {
    new_calls.iter().any(|call| {
        let signature = signature(call);
        history.iter().filter(|seen| **seen == signature).count() >= LOOP_REPEAT_THRESHOLD - 1
    })
}

fn exhaustion(status: Option<u16>, tool_results: &[Value]) -> bool {
    if status.is_some_and(|status| EXHAUSTION_STATUSES.contains(&status)) {
        return true;
    }
    tool_results.iter().any(|result| {
        let content = result
            .get("content")
            .map(text_or_json)
            .unwrap_or_default()
            .to_lowercase();
        EXHAUSTION_KEYWORDS
            .iter()
            .any(|keyword| content.contains(keyword))
    })
}

/// What the new user message says about the reply before it. `allow_satisfaction` is false once
/// the session was credited or before enough turns have passed.
pub fn detect_user_feedback(
    previous_user: Option<&str>,
    current_user: Option<&str>,
    tool_results: &[Value],
    allow_satisfaction: bool,
) -> Signals {
    Signals {
        misalignment: u32::from(misalignment(previous_user, current_user)),
        disengagement: u32::from(matches_any(&DISENGAGEMENT, current_user)),
        satisfaction: u32::from(allow_satisfaction && matches_any(&SATISFACTION, current_user)),
        failure: u32::from(failure(tool_results)),
        ..Signals::default()
    }
}

/// What the new reply says about itself.
pub fn detect_response_signals(
    previous_assistant: Option<&str>,
    current_assistant: Option<&str>,
    tool_call_history: &[String],
    turn: &Turn,
) -> Signals {
    Signals {
        stagnation: u32::from(stagnation(previous_assistant, current_assistant)),
        loop_calls: u32::from(looping(tool_call_history, &turn.tool_calls)),
        exhaustion: u32::from(exhaustion(turn.response_status, &turn.tool_results)),
        ..Signals::default()
    }
}

/// The bandit update of a turn's signals as `(alpha, beta)`: satisfaction is a success;
/// misalignment, stagnation, disengagement and failure are a failure each; a loop half of one;
/// exhaustion is an uptime matter and teaches nothing about quality.
pub fn increments(signals: &Signals) -> (f64, f64) {
    let alpha = f64::from(signals.satisfaction);
    let beta = f64::from(
        signals.misalignment + signals.stagnation + signals.disengagement + signals.failure,
    ) + 0.5 * f64::from(signals.loop_calls);
    (alpha, beta)
}

/// Appends the turn's tool calls to a signature history kept to the newest 20.
pub fn push_tool_calls(history: &mut Vec<String>, calls: &[Value]) {
    history.extend(calls.iter().map(signature));
    if history.len() > TOOL_CALL_HISTORY_MAX {
        let excess = history.len() - TOOL_CALL_HISTORY_MAX;
        history.drain(..excess);
    }
}
