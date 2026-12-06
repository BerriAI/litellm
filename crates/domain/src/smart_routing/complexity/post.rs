//! What happens to a classified tier before a model is picked (§8.24.3), as pure rules over the
//! conversation and the facts of the groups. The order is fixed, as in the reference router: the
//! escalation keyword, stall escalation, the plan-mode floor, the context-window placement, the
//! pick, the modality gate and the health gate. Keyword tier rules and the housekeeping sentinel
//! decide before a classifier is asked and are read from the newest human ask alone: a title
//! request quoted into a later turn must not keep matching.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use super::keywords::{DEFAULT_ESCALATION_KEYWORDS, KeywordMatcher};
use crate::smart_routing::decision::Cause;
use crate::smart_routing::profile::{ComplexityCfg, KeywordTierRule, MaxTokensFromTier};

pub const PLAN_MODE_TOOL_NAME: &str = "exit_plan_mode";

/// Client-owned strings that announce plan mode on the newest turns of a conversation. Clients
/// change them between releases; operators extend the list with `plan_mode_patterns`.
pub const PLAN_MODE_TAIL_SENTINELS: [&str; 2] = ["Plan mode is active", "Plan mode still active"];
pub const PLAN_MODE_SYSTEM_SENTINELS: [&str; 1] = ["You are currently running in \"Plan\" mode."];

/// Wording of the title request a coding agent sends to name a session, as seen on the wire.
pub const HOUSEKEEPING_ASK_SENTINELS: [&str; 2] = [
    "Write the title in the predominant language of the session",
    "You are coming up with a succinct title for a coding session",
];

const REMINDER_OPEN: &str = "<system-reminder>";
const REMINDER_CLOSE: &str = "</system-reminder>";

/// The text of a message content: a string as it is, a list as its text parts joined by a space.
pub fn message_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
            .map(|part| part.get("text").and_then(Value::as_str).unwrap_or_default())
            .collect::<Vec<_>>()
            .join(" ")
            .trim()
            .to_owned(),
        _ => String::new(),
    }
}

/// The reminder delimiters of a profile, lowercased for matching: its own, or the default pair.
pub fn reminder_markers(cfg: &ComplexityCfg) -> Vec<(String, String)> {
    match &cfg.reminder_markers {
        Some(pairs) => pairs
            .iter()
            .map(|pair| {
                (
                    pair.open.to_ascii_lowercase(),
                    pair.close.to_ascii_lowercase(),
                )
            })
            .collect(),
        None => vec![(REMINDER_OPEN.to_owned(), REMINDER_CLOSE.to_owned())],
    }
}

/// The span of each complete block of one marker pair, left to right. The cursor only moves
/// forward and an unclosed opening ends the scan, so the scan is linear in the text.
fn block_spans(lowered: &str, open: &str, close: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    if open.is_empty() || close.is_empty() {
        return spans;
    }
    let mut cursor = 0;
    while let Some(start) = lowered
        .get(cursor..)
        .and_then(|rest| rest.find(open))
        .map(|at| cursor + at)
    {
        let after = start + open.len();
        let Some(end) = lowered
            .get(after..)
            .and_then(|rest| rest.find(close))
            .map(|at| after + at + close.len())
        else {
            break;
        };
        spans.push((start, end));
        cursor = end;
    }
    spans
}

/// `text` without its complete reminder blocks, the text around them kept and joined by a space.
/// Blocks of different pairs may nest or overlap: each gap resumes past the furthest block seen so
/// far. An unclosed opening is not a block. Positions are found on an ASCII-lowercased copy, which
/// keeps every byte offset of `text`.
pub fn strip_reminder_blocks(text: &str, markers: &[(String, String)]) -> String {
    let lowered = text.to_ascii_lowercase();
    let mut spans: Vec<(usize, usize)> = markers
        .iter()
        .flat_map(|(open, close)| block_spans(&lowered, open, close))
        .collect();
    if spans.is_empty() {
        return text.trim().to_owned();
    }
    spans.sort_unstable();
    let mut kept: Vec<&str> = Vec::new();
    let mut from = 0usize;
    for (start, end) in spans {
        kept.extend(
            text.get(from..start)
                .map(str::trim)
                .filter(|piece| !piece.is_empty()),
        );
        from = from.max(end);
    }
    kept.extend(
        text.get(from..)
            .map(str::trim)
            .filter(|piece| !piece.is_empty()),
    );
    kept.join(" ")
}

/// The text a human wrote in a content: reminder blocks removed, surrounding text kept.
pub fn human_text(content: Option<&Value>, markers: &[(String, String)]) -> String {
    strip_reminder_blocks(&message_text(content), markers)
}

/// The conversation of a chat, Messages or Responses body: its `messages`, or its `input` (a string
/// is one user message; items without a role carry no text).
pub fn conversation_of(body: &Value) -> Vec<Value> {
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        return messages.clone();
    }
    match body.get("input") {
        Some(Value::String(text)) => vec![serde_json::json!({ "role": "user", "content": text })],
        Some(Value::Array(items)) => items.clone(),
        _ => Vec::new(),
    }
}

fn role_of(message: &Value) -> Option<&str> {
    message.get("role").and_then(Value::as_str)
}

/// The human asks of the conversation, newest first. A user turn that carries only tool results or
/// reminders has no ask.
pub fn human_asks_newest_first(messages: &[Value], markers: &[(String, String)]) -> Vec<String> {
    messages
        .iter()
        .rev()
        .filter(|message| role_of(message) == Some("user"))
        .map(|message| human_text(message.get("content"), markers))
        .filter(|text| !text.is_empty())
        .collect()
}

/// The newest turn's own human ask, or `None` when that turn is plumbing. Escalation reads this
/// rather than the last ask in the history, which survives across the plumbing turns after it.
pub fn newest_turn_ask(messages: &[Value], markers: &[(String, String)]) -> Option<String> {
    let newest = messages
        .iter()
        .rev()
        .find(|message| role_of(message) == Some("user"))?;
    Some(human_text(newest.get("content"), markers)).filter(|text| !text.is_empty())
}

/// The caller's own system prompt: the last system message that has text.
pub fn system_prompt_of(messages: &[Value]) -> Option<String> {
    messages
        .iter()
        .rev()
        .filter(|message| role_of(message) == Some("system"))
        .map(|message| message_text(message.get("content")))
        .find(|text| !text.is_empty())
}

/// The index of the newest user turn that carries a human ask.
pub fn last_human_ask_index(messages: &[Value], markers: &[(String, String)]) -> Option<usize> {
    messages.iter().rposition(|message| {
        role_of(message) == Some("user") && !human_text(message.get("content"), markers).is_empty()
    })
}

fn is_reminder_only_turn(message: &Value, markers: &[(String, String)]) -> bool {
    if role_of(message) != Some("user") {
        return false;
    }
    let content = message.get("content");
    let text_only = match content {
        Some(Value::String(_)) => true,
        Some(Value::Array(parts)) => parts
            .iter()
            .all(|part| part.get("type").and_then(Value::as_str) == Some("text")),
        _ => false,
    };
    let text = message_text(content);
    text_only && !text.trim().is_empty() && strip_reminder_blocks(&text, markers).is_empty()
}

/// Whether the newest turn carries a human ask (a new ask), rather than being an agent loop's
/// continuation traffic: tool results, assistant turns and non-text content form continuation
/// boundaries, trailing system messages and text-only reminders do not.
pub fn newest_turn_is_human_ask(messages: &[Value], markers: &[(String, String)]) -> bool {
    let newest_activity = messages.iter().rposition(|message| {
        role_of(message) != Some("system") && !is_reminder_only_turn(message, markers)
    });
    match newest_activity {
        Some(index) => last_human_ask_index(messages, markers) == Some(index),
        None => false,
    }
}

/// Whether an assistant turn is in the history: something answered before, so a prompt cache of
/// the conversation exists. Nothing readable counts as continuing.
pub fn conversation_continuing(messages: &[Value]) -> bool {
    messages.is_empty()
        || messages
            .iter()
            .any(|message| role_of(message) == Some("assistant"))
}

/// Whether any message carries an image part.
pub fn contains_image(messages: &[Value]) -> bool {
    messages.iter().any(|message| {
        message
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts.iter().any(|part| {
                    matches!(
                        part.get("type").and_then(Value::as_str),
                        Some("image_url" | "image" | "input_image")
                    )
                })
            })
    })
}

/// The escalation keywords of a profile: its own list, none on a custom tier set (escalation is
/// a feature of the built-in ladder), else the default.
pub fn escalation_keywords(cfg: &ComplexityCfg) -> Vec<String> {
    if cfg.tier_definitions.is_some() {
        return Vec::new();
    }
    match &cfg.escalation_keywords {
        Some(list) => list.clone(),
        None => DEFAULT_ESCALATION_KEYWORDS
            .iter()
            .map(|keyword| (*keyword).to_owned())
            .collect(),
    }
}

/// The first escalation keyword the text contains. Case-sensitive: only the deliberate, shouted
/// form fires, not an incidental mention of the word.
pub fn matched_escalation_keyword<'a>(text: &str, keywords: &'a [String]) -> Option<&'a str> {
    keywords
        .iter()
        .find(|keyword| text.contains(keyword.as_str()))
        .map(String::as_str)
}

/// The housekeeping sentinel in the newest ask: the built-in wording, then the operator's.
pub fn housekeeping_sentinel(newest_ask: &str, extra: &[String]) -> Option<String> {
    HOUSEKEEPING_ASK_SENTINELS
        .iter()
        .copied()
        .chain(extra.iter().map(String::as_str))
        .find(|sentinel| newest_ask.contains(sentinel))
        .map(str::to_owned)
}

fn tool_named(body: &Value, name: &str) -> bool {
    body.get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| {
            tools.iter().any(|tool| {
                let named = |node: &Value| node.get("name").and_then(Value::as_str) == Some(name);
                named(tool) || tool.get("function").is_some_and(named)
            })
        })
}

/// The leading system text of a request: the top-level `system` of the Messages dialect, then the
/// system messages before the first other turn. Leading only, because clients rebuild exactly that
/// on every request; a system message later in the conversation is history.
fn leading_system_texts(body: &Value, messages: &[Value]) -> Vec<String> {
    let mut texts = Vec::new();
    let top = message_text(body.get("system"));
    if !top.is_empty() {
        texts.push(top);
    }
    for message in messages {
        if role_of(message) != Some("system") {
            break;
        }
        let text = message_text(message.get("content"));
        if !text.is_empty() {
            texts.push(text);
        }
    }
    texts
}

/// The plan-mode sentinel the request carries. Three signals scan different scopes: a tool named
/// `exit_plan_mode` in the tools array, a pattern in the leading system text (rebuilt on every
/// request, so current), and a pattern at or after the newest human ask (a client re-injects its
/// reminder with every turn while plan mode lasts, so an exited session's history cannot match).
/// Matching is case-sensitive on raw text.
pub fn plan_mode_sentinel(
    body: &Value,
    messages: &[Value],
    extra: &[String],
    markers: &[(String, String)],
) -> Option<String> {
    if tool_named(body, PLAN_MODE_TOOL_NAME) {
        return Some(PLAN_MODE_TOOL_NAME.to_owned());
    }
    let patterns: Vec<&str> = PLAN_MODE_SYSTEM_SENTINELS
        .iter()
        .chain(PLAN_MODE_TAIL_SENTINELS.iter())
        .copied()
        .chain(extra.iter().map(String::as_str))
        .collect();
    let in_system = leading_system_texts(body, messages)
        .iter()
        .find_map(|text| patterns.iter().find(|pattern| text.contains(**pattern)))
        .map(|pattern| (*pattern).to_owned());
    if in_system.is_some() {
        return in_system;
    }
    let tail_start = last_human_ask_index(messages, markers).unwrap_or(0);
    messages
        .iter()
        .skip(tail_start)
        .map(|message| message_text(message.get("content")))
        .filter(|text| !text.is_empty())
        .find_map(|text| patterns.iter().find(|pattern| text.contains(**pattern)))
        .map(|pattern| (*pattern).to_owned())
}

/// The keyword tier rules of a profile, compiled once.
#[derive(Debug, Clone, Default)]
pub struct KeywordRules {
    rules: Vec<(String, Vec<KeywordMatcher>)>,
}

impl KeywordRules {
    pub fn compile(rules: &[KeywordTierRule]) -> Result<KeywordRules, regex::Error> {
        let rules = rules
            .iter()
            .map(|rule| {
                let matchers = rule
                    .keywords
                    .iter()
                    .map(|keyword| KeywordMatcher::new(keyword))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((rule.tier.clone(), matchers))
            })
            .collect::<Result<Vec<_>, regex::Error>>()?;
        Ok(KeywordRules { rules })
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// The most severe tier a rule of the profile matches in `text`, with the keyword that fired.
    /// Severity, not the order the rules were written in, decides: a text that hits a SIMPLE and a
    /// REASONING keyword routes to REASONING.
    pub fn lexical_override(&self, text: &str, ladder: &Ladder) -> Option<(String, String)> {
        let lowered = text.to_lowercase();
        self.rules
            .iter()
            .filter_map(|(tier, matchers)| {
                let hit = matchers.iter().find(|matcher| matcher.matches(&lowered))?;
                Some((tier.clone(), hit.keyword().to_owned()))
            })
            .max_by_key(|(tier, _)| ladder.severity(tier))
    }
}

/// The tier names of a profile in ascending severity, and which of them have a target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ladder {
    names: Vec<String>,
    configured: BTreeSet<String>,
    built_in: bool,
}

impl Ladder {
    pub fn of(cfg: &ComplexityCfg) -> Ladder {
        Ladder {
            names: cfg.tier_names().into_iter().map(str::to_owned).collect(),
            configured: cfg
                .tiers
                .iter()
                .filter(|(_, target)| !target.is_empty())
                .map(|(name, _)| name.clone())
                .collect(),
            built_in: cfg.tier_definitions.is_none(),
        }
    }

    pub fn severity(&self, tier: &str) -> Option<usize> {
        self.names.iter().position(|name| name == tier)
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// One step up to the next higher configured tier; a custom tier set is not escalated, and
    /// the top configured tier stays where it is, so escalation never routes below the model the
    /// caller would have had.
    pub fn escalate(&self, tier: &str) -> String {
        if !self.built_in {
            return tier.to_owned();
        }
        let Some(at) = self.severity(tier) else {
            return tier.to_owned();
        };
        self.names
            .iter()
            .skip(at + 1)
            .find(|name| self.configured.contains(*name))
            .cloned()
            .unwrap_or_else(|| tier.to_owned())
    }

    /// The higher of `tier` and the plan-mode `floor`.
    pub fn apply_floor(&self, tier: &str, floor: &str) -> String {
        match (self.severity(tier), self.severity(floor)) {
            (Some(at), Some(floor_at)) if at < floor_at => floor.to_owned(),
            _ => tier.to_owned(),
        }
    }

    /// Whether no configured tier outranks `floor`: classification could not raise the answer.
    pub fn floor_is_top(&self, floor: &str) -> bool {
        let Some(at) = self.severity(floor) else {
            return false;
        };
        self.names
            .iter()
            .skip(at + 1)
            .all(|name| !self.configured.contains(name))
    }

    /// The least severe tier that has a target.
    pub fn cheapest_configured(&self) -> Option<&str> {
        self.names
            .iter()
            .find(|name| self.configured.contains(*name))
            .map(String::as_str)
    }
}

/// A tool call of the conversation: the name and canonical arguments, and whether its result was
/// an error (`None` where the surface reports no status).
struct ToolCall {
    signature: (String, String),
    is_error: Option<bool>,
}

fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, Value> = map
                .iter()
                .map(|(key, inner)| (key, canonical(inner)))
                .collect();
            let mut out = Map::new();
            for (key, inner) in sorted {
                out.insert(key.clone(), inner);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        other => other.clone(),
    }
}

fn signature(name: &str, arguments: Option<&Value>) -> (String, String) {
    let parsed = match arguments {
        Some(Value::String(raw)) => serde_json::from_str::<Value>(raw)
            .map(|value| canonical(&value).to_string())
            .unwrap_or_else(|_| raw.clone()),
        Some(other) => canonical(other).to_string(),
        None => "null".to_owned(),
    };
    (name.to_owned(), parsed)
}

fn tool_calls_newest_first(messages: &[Value]) -> Vec<ToolCall> {
    let mut errors: BTreeMap<String, bool> = BTreeMap::new();
    for message in messages {
        if role_of(message) != Some("user") {
            continue;
        }
        let Some(parts) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for part in parts {
            if part.get("type").and_then(Value::as_str) != Some("tool_result") {
                continue;
            }
            if let Some(id) = part.get("tool_use_id").and_then(Value::as_str) {
                let failed = part
                    .get("is_error")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                errors.insert(id.to_owned(), failed);
            }
        }
    }
    let mut calls = Vec::new();
    for message in messages.iter().rev() {
        if role_of(message) != Some("assistant") {
            continue;
        }
        if let Some(parts) = message.get("content").and_then(Value::as_array) {
            for part in parts.iter().rev() {
                if part.get("type").and_then(Value::as_str) != Some("tool_use") {
                    continue;
                }
                let Some(name) = part.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let is_error = part
                    .get("id")
                    .and_then(Value::as_str)
                    .and_then(|id| errors.get(id))
                    .copied();
                calls.push(ToolCall {
                    signature: signature(name, part.get("input")),
                    is_error,
                });
            }
        }
        if let Some(listed) = message.get("tool_calls").and_then(Value::as_array) {
            for call in listed.iter().rev() {
                let function = call.get("function");
                let Some(name) = function
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
                else {
                    continue;
                };
                calls.push(ToolCall {
                    signature: signature(name, function.and_then(|f| f.get("arguments"))),
                    is_error: None,
                });
            }
        }
    }
    calls
}

/// Whether the newest tool call is still part of a stuck pattern: it repeats, or it errored, at
/// least `repeat_threshold` times across the last `window` calls. Both tests are anchored on the
/// newest call, so a task that tried the same thing three times and moved on is not stalled. No
/// state is kept: the window is read again on every classified turn.
pub fn detect_stalled_task(messages: &[Value], window: u32, repeat_threshold: u32) -> bool {
    if repeat_threshold == 0 {
        return false;
    }
    let window = usize::try_from(window).unwrap_or(usize::MAX);
    let threshold = usize::try_from(repeat_threshold).unwrap_or(usize::MAX);
    let recent: Vec<ToolCall> = tool_calls_newest_first(messages)
        .into_iter()
        .take(window)
        .collect();
    let Some(newest) = recent.first() else {
        return false;
    };
    if recent.len() < threshold {
        return false;
    }
    let repeats = recent
        .iter()
        .filter(|call| call.signature == newest.signature)
        .count();
    if repeats >= threshold {
        return true;
    }
    newest.is_error == Some(true)
        && recent
            .iter()
            .filter(|call| call.is_error == Some(true))
            .count()
            >= threshold
}

/// What is known of a group a request may be placed on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupFacts {
    /// The smallest context window any deployment of the group declares.
    pub window: Option<u64>,
    /// Some deployment of the group declares none.
    pub window_unknown: bool,
    /// No deployment of the group is declared text-only.
    pub accepts_images: bool,
    /// The group has a deployment that can serve now.
    pub healthy: bool,
}

impl GroupFacts {
    /// A group nothing is known of: no window, images not ruled out, healthy.
    pub const UNKNOWN: GroupFacts = GroupFacts {
        window: None,
        window_unknown: true,
        accepts_images: true,
        healthy: true,
    };
}

fn window_can_hold(window: Option<u64>, needed: u64, buffer: f64) -> bool {
    window.is_none_or(|window| needed <= buffer_of(window, buffer))
}

/// Whether a group with `facts` may hold `needed` tokens; an unknown window may.
pub fn can_hold(facts: GroupFacts, needed: u64, buffer: f64) -> bool {
    window_can_hold(facts.window, needed, buffer)
}

fn buffer_of(window: u64, buffer: f64) -> u64 {
    (window as f64 * buffer).trunc() as u64
}

fn provably_fits(facts: GroupFacts, needed: u64, buffer: f64) -> bool {
    facts
        .window
        .is_some_and(|window| needed <= buffer_of(window, buffer))
        && !facts.window_unknown
}

/// What the placement rules read.
pub struct PlaceInput<'a> {
    pub ladder: &'a Ladder,
    /// The groups of each tier the caller may use, in the order a tier prefers them.
    pub pools: &'a BTreeMap<String, Vec<String>>,
    pub facts: &'a BTreeMap<String, GroupFacts>,
    pub fallback_tier: Option<&'a str>,
    /// The default target when the caller may use it.
    pub default_group: Option<&'a str>,
    pub escalation_keyword: bool,
    pub stalled: bool,
    pub plan_floor: Option<&'a str>,
    /// The input tokens of the request, counted by a real tokenizer; `None` leaves the context
    /// placement alone.
    pub needed_tokens: Option<u64>,
    pub window_buffer: f64,
    pub has_images: bool,
    pub modality_routing: bool,
}

impl PlaceInput<'_> {
    fn facts_of(&self, group: &str) -> GroupFacts {
        self.facts
            .get(group)
            .copied()
            .unwrap_or(GroupFacts::UNKNOWN)
    }

    fn fits(&self, group: &str) -> bool {
        self.needed_tokens.is_none_or(|needed| {
            window_can_hold(self.facts_of(group).window, needed, self.window_buffer)
        })
    }

    fn pool(&self, tier: &str) -> &[String] {
        self.pools.get(tier).map_or(&[], Vec::as_slice)
    }

    /// The groups that accept the request's images and fit its tokens: every pool entry of every
    /// tier and the default.
    fn image_eligible(&self) -> BTreeSet<&str> {
        self.pools
            .values()
            .flatten()
            .map(String::as_str)
            .chain(self.default_group)
            .filter(|group| self.facts_of(group).accepts_images && self.fits(group))
            .collect()
    }
}

/// Where a request was placed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placed {
    /// The tier of the group; `None` when the default target took over and no tier was decided.
    pub tier: Option<String>,
    pub group: String,
    pub cause: Cause,
    /// The escalation keyword moved the tier up.
    pub escalated: bool,
    /// The tier the context-window placement moved the request away from.
    pub context_original_tier: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PlaceError {
    /// The request has images, modality routing is on, and no group at or above the decided tier
    /// (nor the default) accepts images.
    #[error("no group at or above the decided tier accepts the request's images")]
    NoImageCapableGroup,
    /// No tier of the profile and no default target has a group the caller may use.
    #[error("no group the caller may use")]
    NoGroup,
}

/// The context-window placement: the tier and the groups of it the request may go to, when the
/// decided tier's pool cannot all hold the prompt. Only a counted prompt moves a request, only to
/// groups whose every deployment declares a fitting window; a group with an unknown window is
/// never moved on faith in either direction.
fn context_placement(tier: &str, input: &PlaceInput<'_>) -> Option<(String, Vec<String>)> {
    let needed = input.needed_tokens?;
    let pool = input.pool(tier);
    if pool.is_empty() {
        return None;
    }
    let buffer = input.window_buffer;
    let in_tier: Vec<String> = pool
        .iter()
        .filter(|group| window_can_hold(input.facts_of(group).window, needed, buffer))
        .cloned()
        .collect();
    if in_tier.len() == pool.len() {
        return None;
    }
    if !in_tier.is_empty() {
        return Some((tier.to_owned(), in_tier));
    }
    let at = input.ladder.severity(tier)?;
    input.ladder.names().iter().skip(at + 1).find_map(|name| {
        let proven: Vec<String> = input
            .pool(name)
            .iter()
            .filter(|group| provably_fits(input.facts_of(group), needed, buffer))
            .cloned()
            .collect();
        (!proven.is_empty()).then(|| (name.clone(), proven))
    })
}

/// The first of `allowed` (else of the tier's whole pool), then the same for the fallback tier.
fn pick(
    tier: &str,
    allowed: Option<&[String]>,
    input: &PlaceInput<'_>,
) -> Option<(String, String)> {
    let from_pool = |tier: &str, allowed: Option<&[String]>| {
        let pool = input.pool(tier);
        pool.iter()
            .find(|group| allowed.is_none_or(|allowed| allowed.contains(group)))
            .map(|group| (tier.to_owned(), group.clone()))
    };
    from_pool(tier, allowed).or_else(|| {
        input
            .fallback_tier
            .filter(|fallback| *fallback != tier)
            .and_then(|fallback| from_pool(fallback, None))
    })
}

/// Places a request the classifier gave `classified` (cause `base_cause`): escalation, stall
/// escalation, the plan-mode floor, the context-window placement, the pick, the modality gate and
/// the health gate, in that order. A request that finds no tier with a usable group goes to the
/// default target.
pub fn place(
    classified: &str,
    base_cause: Cause,
    input: &PlaceInput<'_>,
) -> Result<Placed, PlaceError> {
    let mut tier = classified.to_owned();
    if input.escalation_keyword {
        tier = input.ladder.escalate(&tier);
    }
    let escalated = tier != classified;
    if input.stalled {
        tier = input.ladder.escalate(&tier);
    }
    let pre_floor = tier.clone();
    if let Some(floor) = input.plan_floor {
        tier = input.ladder.apply_floor(&tier, floor);
    }
    let cause = if tier != pre_floor {
        Cause::PlanMode
    } else {
        base_cause
    };
    let decided = tier.clone();
    let (tier, allowed) = match context_placement(&tier, input) {
        Some((moved, allowed)) => (moved, Some(allowed)),
        None => (tier, None),
    };
    let context_original_tier = (tier != decided).then_some(decided);
    let mut placed = match pick(&tier, allowed.as_deref(), input) {
        Some((tier, group)) => Placed {
            tier: Some(tier),
            group,
            cause,
            escalated,
            context_original_tier,
        },
        None => Placed {
            tier: None,
            group: input.default_group.ok_or(PlaceError::NoGroup)?.to_owned(),
            cause: Cause::DefaultModelFallback,
            escalated,
            context_original_tier,
        },
    };
    placed = modality_gate(placed, input)?;
    Ok(health_gate(placed, input))
}

fn modality_gate(placed: Placed, input: &PlaceInput<'_>) -> Result<Placed, PlaceError> {
    if !input.modality_routing || !input.has_images || input.facts_of(&placed.group).accepts_images
    {
        return Ok(placed);
    }
    let eligible = input.image_eligible();
    let start = placed
        .tier
        .as_deref()
        .and_then(|tier| input.ladder.severity(tier))
        .unwrap_or(0);
    let moved = input.ladder.names().iter().skip(start).find_map(|name| {
        input
            .pool(name)
            .iter()
            .find(|group| eligible.contains(group.as_str()))
            .map(|group| (name.clone(), group.clone()))
    });
    if let Some((tier, group)) = moved {
        let same_tier = placed.tier.as_deref() == Some(tier.as_str());
        return Ok(Placed {
            cause: if same_tier {
                placed.cause
            } else {
                Cause::ModalityEscalation
            },
            tier: Some(tier),
            group,
            ..placed
        });
    }
    match input.default_group {
        Some(default) if input.plan_floor.is_none() && eligible.contains(default) => Ok(Placed {
            tier: None,
            group: default.to_owned(),
            cause: Cause::ModalityEscalation,
            ..placed
        }),
        _ => Err(PlaceError::NoImageCapableGroup),
    }
}

/// A group that cannot serve is replaced by a servable peer of its tier, and when the request was
/// moved for its context or its images also by one of a higher tier; the default target is the
/// last resort, never under a plan-mode floor. When nothing can serve, the placement stands.
fn health_gate(placed: Placed, input: &PlaceInput<'_>) -> Placed {
    let Some(decided) = placed.tier.clone() else {
        return placed;
    };
    let current = input.facts_of(&placed.group);
    if current.healthy && input.fits(&placed.group) {
        return placed;
    }
    let eligible = (input.modality_routing && input.has_images).then(|| input.image_eligible());
    let widened = placed.context_original_tier.is_some()
        || input.pool(&decided).iter().any(|group| !input.fits(group))
        || eligible.is_some();
    let start = input.ladder.severity(&decided).unwrap_or(0);
    let tiers: Vec<&String> = if widened {
        input.ladder.names().iter().skip(start).collect()
    } else {
        input
            .ladder
            .names()
            .iter()
            .filter(|name| **name == decided)
            .collect()
    };
    for tier in tiers {
        let peer = input.pool(tier).iter().find(|group| {
            **group != placed.group
                && input.fits(group)
                && input.facts_of(group).healthy
                && eligible
                    .as_ref()
                    .is_none_or(|eligible| eligible.contains(group.as_str()))
                && (!widened
                    || *tier == decided
                    || input.needed_tokens.is_none_or(|needed| {
                        provably_fits(input.facts_of(group), needed, input.window_buffer)
                    }))
        });
        if let Some(group) = peer {
            return Placed {
                tier: Some(tier.clone()),
                group: group.clone(),
                cause: Cause::HealthFailover,
                ..placed
            };
        }
    }
    match input.default_group {
        Some(default)
            if input.plan_floor.is_none()
                && default != placed.group
                && input.fits(default)
                && input.facts_of(default).healthy
                && eligible
                    .as_ref()
                    .is_none_or(|eligible| eligible.contains(default)) =>
        {
            Placed {
                tier: None,
                group: default.to_owned(),
                cause: Cause::HealthDefaultFallback,
                ..placed
            }
        }
        _ => placed,
    }
}

/// The output ceiling a tier's group sets on a request (`max_tokens_from_tier_model`): `Off` sets
/// none; `On` is the smaller of the caller's value and the ceiling (the ceiling when the
/// caller sent none; user ruling 2026-12-04), so it never raises a caller's cap; `Clamp` lowers a
/// caller's larger value and fills one the caller left out, and leaves a smaller one as it is. `None`
/// leaves the request as it is. The cap is still bounded by admission's `max_output`. The call
/// pipeline never lets it lower a client's cap: only tiers whose models can produce the client's
/// cap are eligible, and the cap sent is the larger of the two (user ruling 2026-12-06, ruling 97).
pub fn tier_output_cap(
    policy: MaxTokensFromTier,
    caller: Option<u64>,
    tier_ceiling: Option<u64>,
) -> Option<u64> {
    let ceiling = tier_ceiling.filter(|ceiling| *ceiling > 0)?;
    match (policy, caller) {
        (MaxTokensFromTier::Off, _) => None,
        (MaxTokensFromTier::On, Some(asked)) => Some(asked.min(ceiling)),
        (MaxTokensFromTier::On, None) => Some(ceiling),
        (MaxTokensFromTier::Clamp, Some(asked)) if asked > ceiling => Some(ceiling),
        (MaxTokensFromTier::Clamp, Some(_)) => None,
        (MaxTokensFromTier::Clamp, None) => Some(ceiling),
    }
}
