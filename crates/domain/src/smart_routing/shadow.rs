//! Shadow evaluation rules (§8.24.7): which requests are sampled, what a job may ask for, and the
//! blind pairwise judge's prompt, verdict and unmasking. Nothing here touches a request's own
//! response: a shadow run only duplicates the call and compares.

use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ids::ModelGroupId;

pub const DEFAULT_JUDGE_MODEL: &str = "anthropic/claude-sonnet-5";
pub const DEFAULT_DURATION_DAYS: u32 = 7;
pub const MAX_DURATION_DAYS: u32 = 30;
pub const MAX_TARGETS: usize = 100;
pub const MAX_FORWARD_ROUTERS: usize = 4;
/// Every attempt of a job counts against this internal safety valve; the legacy `max_turns` input
/// is refused.
pub const MAX_ATTEMPTS: u32 = 10_000;
pub const JUDGE_MAX_OUTPUT_TOKENS: u32 = 4096;
pub const MAX_JUDGE_PROMPT_CHARS: usize = 24_000;
pub const MAX_JUDGE_RESPONSE_CHARS: usize = 8_000;
pub const MAX_JUDGE_TOOL_DEFS_CHARS: usize = 2_000;
/// Replays in flight per gateway instance; the rest are shed.
pub const DEFAULT_CONCURRENCY: usize = 16;

/// Whether the request falls in the shadowed slice: the first eight bytes of
/// `sha256("{job_id}:{request_id}")` as a fraction of 2^64, times 100, below `percentage`. The
/// same request always gives the same answer, so retries and instances agree. `percentage` has at
/// most two decimals (validated), so the comparison is done in integers: `hash * 10_000 <
/// hundredths * 2^64`.
pub fn sample(job_id: &str, request_id: &str, percentage: Decimal) -> bool {
    let digest = Sha256::digest(format!("{job_id}:{request_id}").as_bytes());
    let mut head = [0u8; 8];
    head.iter_mut()
        .zip(digest.iter())
        .for_each(|(slot, byte)| *slot = *byte);
    let hash = u128::from(u64::from_be_bytes(head));
    let hundredths = (percentage * Decimal::from(100))
        .trunc()
        .to_u128()
        .unwrap_or(0);
    hash * 10_000 < hundredths << 64
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Forward,
    Reverse,
}

/// What a start request asks for.
#[derive(Debug, Clone, PartialEq)]
pub struct JobRequest {
    /// Key, team and user targets together.
    pub targets: usize,
    pub direction: Direction,
    pub router_groups: Vec<String>,
    pub baseline_model: Option<String>,
    pub judge_model: Option<String>,
    /// The judge is an ordinary model (not a router group).
    pub judge_is_ordinary: bool,
    /// The judge is a model one of the candidate routers sends traffic to.
    pub judge_is_router_target: bool,
    pub shadow_percentage: Decimal,
    pub duration_days: Option<u32>,
    pub max_budget: Option<Decimal>,
    /// The legacy `max_turns` input was supplied.
    pub max_turns_given: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidJob {
    pub judge_model: String,
    pub duration_days: u32,
    pub max_budget: Decimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobIssue {
    TargetCount,
    Percentage,
    PercentagePrecision,
    JudgeNotOrdinary,
    JudgeIsRouterTarget,
    Duration,
    Budget,
    MaxTurnsRefused,
    RouterCount,
    BaselineModel,
}

/// Checks a start request. `shadow_percentage` is 0.1 to 100 with at most two decimals; targets
/// are 1 to 100; the judge (default `anthropic/claude-sonnet-5`) must be an ordinary model that is
/// not a target of a candidate router; the duration is 1 to 30 days (default 7); the budget per
/// target is 0.01 to 10,000 (default 10); a forward job names 1 to 4 routers and no baseline, a
/// reverse job exactly one router and a baseline model.
pub fn validate_job(request: &JobRequest) -> Result<ValidJob, JobIssue> {
    if request.max_turns_given {
        return Err(JobIssue::MaxTurnsRefused);
    }
    if !(1..=MAX_TARGETS).contains(&request.targets) {
        return Err(JobIssue::TargetCount);
    }
    if request.shadow_percentage < Decimal::new(1, 1)
        || request.shadow_percentage > Decimal::from(100)
    {
        return Err(JobIssue::Percentage);
    }
    if request.shadow_percentage.normalize().scale() > 2 {
        return Err(JobIssue::PercentagePrecision);
    }
    let routers = request.router_groups.len();
    let routers_ok = match request.direction {
        Direction::Forward => (1..=MAX_FORWARD_ROUTERS).contains(&routers),
        Direction::Reverse => routers == 1,
    };
    if !routers_ok {
        return Err(JobIssue::RouterCount);
    }
    let baseline_ok = match request.direction {
        Direction::Forward => request.baseline_model.is_none(),
        Direction::Reverse => request
            .baseline_model
            .as_deref()
            .is_some_and(|model| !model.trim().is_empty()),
    };
    if !baseline_ok {
        return Err(JobIssue::BaselineModel);
    }
    if !request.judge_is_ordinary {
        return Err(JobIssue::JudgeNotOrdinary);
    }
    if request.judge_is_router_target {
        return Err(JobIssue::JudgeIsRouterTarget);
    }
    let duration_days = request.duration_days.unwrap_or(DEFAULT_DURATION_DAYS);
    if !(1..=MAX_DURATION_DAYS).contains(&duration_days) {
        return Err(JobIssue::Duration);
    }
    let max_budget = request.max_budget.unwrap_or(Decimal::from(10));
    if max_budget < Decimal::new(1, 2) || max_budget > Decimal::from(10_000) {
        return Err(JobIssue::Budget);
    }
    Ok(ValidJob {
        judge_model: request
            .judge_model
            .clone()
            .unwrap_or_else(|| DEFAULT_JUDGE_MODEL.to_owned()),
        duration_days,
        max_budget,
    })
}

pub const JUDGE_SYSTEM_PROMPT: &str =
    "You are an impartial quality judge comparing two responses to the same conversation.

The responses are labeled A and B in random order. You do not know which system produced which.

A response may be prose, or a tool call shown as `[tool call] name(arguments)` if the
assistant chose to act instead of answering directly. A tool call is not a defect: judge
whether calling that tool was the right response to the conversation, the same as you
would judge prose.

Criteria: correctness, completeness, clarity, conciseness.

Return ONLY valid JSON in this exact format, no other text:
{
  \"preference\": \"A\" | \"B\" | \"tie\",
  \"confidence\": <0.0 to 1.0>
}";

fn head(text: &str, chars: usize) -> String {
    text.chars().take(chars).collect()
}

fn tail(text: &str, chars: usize) -> String {
    let total = text.chars().count();
    text.chars().skip(total.saturating_sub(chars)).collect()
}

/// The judge's user prompt under one character budget: each response and the tool definitions are
/// capped at their own limits, and the conversation tail gets what is left of 24,000 characters.
pub fn judge_user_prompt(
    conversation: &str,
    response_a: &str,
    response_b: &str,
    tool_definitions: &str,
) -> String {
    let a = head(response_a, MAX_JUDGE_RESPONSE_CHARS);
    let b = head(response_b, MAX_JUDGE_RESPONSE_CHARS);
    let tools = head(tool_definitions, MAX_JUDGE_TOOL_DEFS_CHARS);
    let prefix = if tools.is_empty() {
        String::new()
    } else {
        format!("{tools}\n\n")
    };
    let used = a.chars().count() + b.chars().count() + prefix.chars().count();
    let budget = MAX_JUDGE_PROMPT_CHARS.saturating_sub(used);
    format!(
        "{prefix}Conversation:\n{}\n\nResponse A:\n{a}\n\nResponse B:\n{b}\n\nWhich response is better?",
        tail(conversation, budget)
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
enum Label {
    A,
    B,
    #[serde(rename = "tie")]
    Tie,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawVerdict {
    preference: Label,
    confidence: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Real,
    Shadow,
    Tie,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Verdict {
    pub outcome: Outcome,
    pub confidence: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the judge's answer is not a verdict")]
pub struct VerdictError;

/// Parses the judge's answer and unmasks it. `swapped` says the shadow reply was shown as A. A
/// reply that is not exactly `{preference: A|B|tie, confidence: 0..=1}` is an error, never a
/// default.
pub fn parse_verdict(answer: &str, swapped: bool) -> Result<Verdict, VerdictError> {
    let raw: RawVerdict = serde_json::from_str(answer.trim()).map_err(|_| VerdictError)?;
    if !raw.confidence.is_finite() || !(0.0..=1.0).contains(&raw.confidence) {
        return Err(VerdictError);
    }
    let outcome = match (raw.preference, swapped) {
        (Label::Tie, _) => Outcome::Tie,
        (Label::A, false) | (Label::B, true) => Outcome::Real,
        (Label::B, false) | (Label::A, true) => Outcome::Shadow,
    };
    Ok(Verdict {
        outcome,
        confidence: raw.confidence,
    })
}

/// The endpoint family a sampled request came in on. Only these three are sampled; each is
/// normalized to a chat request for the replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Surface {
    Chat,
    Messages,
    Responses,
}

/// What the post-call hook keeps of a sampled turn, so the replay needs nothing else of the
/// request: the chat-shaped request and the real reply's judgeable text, with the facts the
/// attempt records. The staged value is sealed under the team data key; none of it enters the
/// outbox.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StagedTurn {
    /// The chat-shaped request (model and stream are set per arm by [`replay_request`]).
    pub chat: Value,
    pub real_reply: String,
    /// The model group the client named.
    pub requested_model: String,
    /// The router group that routed the call, when one did.
    pub router: Option<ModelGroupId>,
    /// The model group that served the call.
    pub served_model: String,
    pub tier: Option<String>,
    pub classifier_cost: Option<Decimal>,
}

fn text_of(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| match part {
                Value::String(text) => Some(text.as_str()),
                Value::Object(map) => map.get("text").and_then(Value::as_str),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn invocation(name: Option<&Value>, arguments: Option<&Value>) -> String {
    let name = name
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .unwrap_or("unnamed");
    let arguments = match arguments {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    };
    format!("[tool call] {name}({arguments})")
}

fn joined(prose: String, calls: Vec<String>) -> String {
    if calls.is_empty() {
        return prose;
    }
    let calls = calls.join(", ");
    if prose.is_empty() {
        calls
    } else {
        format!("{prose} {calls}")
    }
}

fn chat_reply(response: &Value) -> String {
    let Some(message) = response.pointer("/choices/0/message") else {
        return String::new();
    };
    let prose = text_of(message.get("content"));
    let mut calls: Vec<String> = message
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .map(|call| {
                    let payload = call.get("function").or_else(|| call.get("custom"));
                    let payload = payload.unwrap_or(call);
                    invocation(
                        payload.get("name"),
                        payload.get("arguments").or_else(|| payload.get("input")),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    if calls.is_empty()
        && let Some(call) = message.get("function_call")
    {
        calls.push(invocation(call.get("name"), call.get("arguments")));
    }
    joined(prose, calls)
}

fn messages_reply(response: &Value) -> String {
    let blocks = response
        .get("content")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let prose: String = blocks
        .iter()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .collect();
    let calls = blocks
        .iter()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("tool_use"))
        .map(|block| invocation(block.get("name"), block.get("input")))
        .collect();
    joined(prose, calls)
}

fn responses_reply(response: &Value) -> String {
    let items = response
        .get("output")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let kind = |item: &Value| item.get("type").and_then(Value::as_str).map(str::to_owned);
    let prose: String = items
        .iter()
        .filter(|item| kind(item).as_deref() == Some("message"))
        .flat_map(|item| {
            item.get("content")
                .and_then(Value::as_array)
                .map_or(&[][..], Vec::as_slice)
        })
        .filter(|part| part.get("type").and_then(Value::as_str) == Some("output_text"))
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect();
    let calls = items
        .iter()
        .filter(|item| {
            matches!(
                kind(item).as_deref(),
                Some("function_call" | "custom_tool_call")
            )
        })
        .map(|item| {
            invocation(
                item.get("name"),
                item.get("arguments").or_else(|| item.get("input")),
            )
        })
        .collect();
    joined(prose, calls)
}

/// The judgeable text of a complete response: its prose, and every tool call as
/// `[tool call] name(arguments)` after it, so a judge built for prose can still read an answer
/// that acted instead of speaking. Empty when there is neither.
pub fn reply_text(surface: Surface, response: &Value) -> String {
    match surface {
        Surface::Chat => chat_reply(response),
        Surface::Messages => messages_reply(response),
        Surface::Responses => responses_reply(response),
    }
}

/// Whether a chat-shaped request can be replayed comparably: a hosted web search is run by the
/// provider and a shadow arm cannot repeat it.
pub fn replayable(chat: &Value) -> bool {
    if chat.get("web_search_options").is_some_and(|v| !v.is_null()) {
        return false;
    }
    chat.get("tools")
        .and_then(Value::as_array)
        .is_none_or(|tools| {
            tools.iter().all(|tool| {
                tool.get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("function")
                    == "function"
            })
        })
}

/// The request of one arm: the staged chat request addressed to `model`, one non-streamed
/// completion. Nothing of the original's transport or caller metadata goes along.
pub fn replay_request(chat: &Value, model: &str) -> Value {
    let mut request = chat.clone();
    if let Value::Object(map) = &mut request {
        for key in ["stream", "stream_options", "metadata", "user"] {
            map.remove(key);
        }
        map.insert("model".to_owned(), Value::String(model.to_owned()));
        map.insert("stream".to_owned(), Value::Bool(false));
    }
    request
}

/// The conversation as the judge reads it: one `role: text` line per message.
pub fn conversation_text(chat: &Value) -> String {
    chat.get("messages")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .map(|message| {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            format!("{role}: {}", text_of(message.get("content")))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The tool definitions of the request as the judge reads them (empty without tools).
pub fn tool_definitions_text(chat: &Value) -> String {
    chat.get("tools")
        .filter(|tools| tools.as_array().is_some_and(|tools| !tools.is_empty()))
        .map(Value::to_string)
        .unwrap_or_default()
}

/// The chat request of the judge: temperature 0, 4096 output tokens, one non-streamed turn.
pub fn judge_request(model: &str, user_prompt: &str) -> Value {
    serde_json::json!({
        "model": model,
        "temperature": 0,
        "max_tokens": JUDGE_MAX_OUTPUT_TOKENS,
        "stream": false,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    })
}

/// What the post-call hook staged for a request of a shadowed target: the turn to replay, or the
/// fact that it cannot be judged (a stream, no judgeable reply, a hosted web search, a shape with
/// no chat form), so that the consumer counts it instead of mistaking it for a lost body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Staged {
    Turn(Box<StagedTurn>),
    Unjudgeable,
}
