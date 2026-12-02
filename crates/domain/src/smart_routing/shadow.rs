//! Shadow evaluation rules (§8.24.7): which requests are sampled, what a job may ask for, and the
//! blind pairwise judge's prompt, verdict and unmasking. Nothing here touches a request's own
//! response: a shadow run only duplicates the call and compares.

use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use serde::Deserialize;
use sha2::{Digest, Sha256};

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
