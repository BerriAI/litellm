//! Which messages of an over-long request survive compression (design §8.23.10, the reference
//! `litellm/compression/compress.py`): the protected set is never touched, a tool exchange is kept
//! or dropped as a unit, and the remaining messages are kept greedily by relevance until the
//! target is reached. Everything else becomes a stub that names the key to retrieve it by.
//!
//! The domain owns no tokenizer. The caller states the token count of every message, and a
//! message that is cut to fit is counted in proportion to the characters kept.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use regex::Regex;

/// The weight of BM25 in the hybrid score; the embedding score has the rest.
pub const BM25_WEIGHT: f64 = 0.4;
/// A message is only cut to fit when at least this many tokens of the budget are left.
const MIN_TRUNCATE_TOKENS: u64 = 100;
const CHARS_PER_TOKEN: u64 = 3;
const MIN_TRUNCATE_CHARS: u64 = 100;
const KEY_SEARCH_CHARS: usize = 2000;
const KEY_MAX_CHARS: usize = 128;
const TYPE_SAMPLE_CHARS: usize = 5000;
/// Name of the tool the model retrieves dropped content with.
pub const RETRIEVE_TOOL: &str = "litellm_content_retrieve";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Other,
}

/// One message as the planner sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Msg {
    pub role: Role,
    /// The message as text: text blocks and the text of tool results.
    pub text: String,
    pub tokens: u64,
    /// The message or one of its blocks carries a `cache_control` breakpoint.
    pub cache_control: bool,
    pub tool_use_ids: Vec<String>,
    pub tool_result_ids: Vec<String>,
}

/// Why a request is passed through unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Skip {
    #[error("the request is within the trigger")]
    BelowTrigger,
    #[error("a tool call is not answered by the next message")]
    InvalidToolSequence,
}

/// The messages that are never compressed: every system message, the last user message, the last
/// assistant message, and everything up to the last `cache_control` breakpoint (the provider's
/// prompt cache prefix is pinned to the exact bytes of those rows).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Protected(BTreeSet<usize>);

impl Protected {
    pub fn of(msgs: &[Msg]) -> Protected {
        let mut set = BTreeSet::new();
        let last_of = |role: Role| msgs.iter().rposition(|m| m.role == role);
        set.extend(
            msgs.iter()
                .enumerate()
                .filter(|(_, m)| m.role == Role::System)
                .map(|(i, _)| i),
        );
        set.extend(last_of(Role::User));
        set.extend(last_of(Role::Assistant));
        if let Some(last) = msgs.iter().rposition(|m| m.cache_control) {
            set.extend(0..=last);
        }
        Protected(set)
    }

    pub fn contains(&self, index: usize) -> bool {
        self.0.contains(&index)
    }

    pub fn indices(&self) -> &BTreeSet<usize> {
        &self.0
    }
}

/// The relevance of every message, by index; a message without a score has none.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Scores(pub Vec<f64>);

impl Scores {
    fn at(&self, index: usize) -> f64 {
        self.0.get(index).copied().unwrap_or(0.0)
    }
}

fn min_max(scores: &[f64]) -> Vec<f64> {
    let min = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let range = max - min;
    if !range.is_finite() || range == 0.0 {
        return vec![0.0; scores.len()];
    }
    scores.iter().map(|s| (s - min) / range).collect()
}

/// `0.4 * BM25 + 0.6 * embedding`, each min-max normalised.
pub fn hybrid(bm25: &[f64], embedding: &[f64]) -> Scores {
    let (a, b) = (min_max(bm25), min_max(embedding));
    Scores(
        a.iter()
            .zip(&b)
            .map(|(x, y)| BM25_WEIGHT * x + (1.0 - BM25_WEIGHT) * y)
            .collect(),
    )
}

/// The default target of a trigger: seven tenths (the reference code, not its docstring).
pub fn default_target(trigger: u64) -> u64 {
    trigger.saturating_mul(7) / 10
}

/// Each assistant message that calls tools with the user message that must answer all of them.
fn tool_spans(msgs: &[Msg]) -> Result<Vec<(usize, usize)>, Skip> {
    let mut spans = Vec::new();
    let mut i = 0;
    while let Some(msg) = msgs.get(i) {
        if msg.role != Role::Assistant || msg.tool_use_ids.is_empty() {
            i += 1;
            continue;
        }
        let answer = msgs
            .get(i + 1)
            .filter(|next| next.role == Role::User && !next.tool_result_ids.is_empty())
            .ok_or(Skip::InvalidToolSequence)?;
        if !msg
            .tool_use_ids
            .iter()
            .all(|id| answer.tool_result_ids.contains(id))
        {
            return Err(Skip::InvalidToolSequence);
        }
        spans.push((i, i + 1));
        i += 2;
    }
    Ok(spans)
}

/// What to do with each message.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Plan {
    /// Messages that stay as they are.
    pub keep: BTreeSet<usize>,
    /// Kept messages that are cut to this many tokens.
    pub truncate: BTreeMap<usize, u64>,
    /// Members of a dropped tool exchange: removed, because half an exchange is invalid.
    pub dropped: BTreeSet<usize>,
    /// Messages replaced by a stub.
    pub stubs: BTreeSet<usize>,
}

struct Unit {
    score: f64,
    indices: Vec<usize>,
    single: bool,
}

fn truncated_tokens(msg: &Msg, max_tokens: u64) -> u64 {
    let cut = truncate_text(&msg.text, max_tokens);
    let total = msg.text.chars().count() as u64;
    if total == 0 {
        return 0;
    }
    let kept = cut.chars().count() as u64;
    (msg.tokens.saturating_mul(kept)).div_ceil(total)
}

/// Chooses what stays. A request within `trigger` tokens is [`Skip::BelowTrigger`].
pub fn plan(
    msgs: &[Msg],
    trigger: u64,
    target: u64,
    protected: &Protected,
    scores: &Scores,
) -> Result<Plan, Skip> {
    let total: u64 = msgs.iter().map(|m| m.tokens).sum();
    if total <= trigger {
        return Err(Skip::BelowTrigger);
    }
    let spans = tool_spans(msgs)?;
    let mut keep: BTreeSet<usize> = protected.indices().clone();
    for (a, b) in &spans {
        if keep.contains(a) || keep.contains(b) {
            keep.insert(*a);
            keep.insert(*b);
        }
    }
    let in_span: BTreeSet<usize> = spans.iter().flat_map(|(a, b)| [*a, *b]).collect();
    let tokens_of = |i: usize| msgs.get(i).map_or(0, |m| m.tokens);
    let mut current: u64 = keep.iter().map(|i| tokens_of(*i)).sum();
    let mut units: Vec<Unit> = (0..msgs.len())
        .filter(|i| !in_span.contains(i) && !keep.contains(i))
        .map(|i| Unit {
            score: scores.at(i),
            indices: vec![i],
            single: true,
        })
        .collect();
    units.extend(
        spans
            .iter()
            .filter(|(a, b)| !keep.contains(a) && !keep.contains(b))
            .map(|(a, b)| Unit {
                score: scores.at(*a).max(scores.at(*b)),
                indices: vec![*a, *b],
                single: false,
            }),
    );
    units.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut truncate = BTreeMap::new();
    for unit in &units {
        if unit.indices.iter().any(|i| keep.contains(i)) {
            continue;
        }
        let tokens: u64 = unit.indices.iter().map(|i| tokens_of(*i)).sum();
        let remaining = target.saturating_sub(current);
        if remaining == 0 {
            break;
        }
        if current.saturating_add(tokens) <= target {
            keep.extend(unit.indices.iter().copied());
            current += tokens;
        } else if unit.single && remaining >= MIN_TRUNCATE_TOKENS {
            let Some(index) = unit.indices.first().copied() else {
                continue;
            };
            let Some(msg) = msgs.get(index) else { continue };
            truncate.insert(index, remaining);
            keep.insert(index);
            current = current.saturating_add(truncated_tokens(msg, remaining));
        }
    }
    let dropped: BTreeSet<usize> = spans
        .iter()
        .filter(|(a, b)| !keep.contains(a) && !keep.contains(b))
        .flat_map(|(a, b)| [*a, *b])
        .collect();
    let stubs = (0..msgs.len())
        .filter(|i| !keep.contains(i) && !dropped.contains(i))
        .collect();
    Ok(Plan {
        keep,
        truncate,
        dropped,
        stubs,
    })
}

/// The first 70% and the last 30% of the lines of `text` when it is more than `max_tokens` allows.
pub fn truncate_text(text: &str, max_tokens: u64) -> String {
    let target_chars = max_tokens
        .saturating_mul(CHARS_PER_TOKEN)
        .max(MIN_TRUNCATE_CHARS);
    let chars = text.chars().count() as u64;
    if chars <= target_chars {
        return text.to_owned();
    }
    let lines: Vec<&str> = text.split('\n').collect();
    let count = lines.len() as u64;
    let average = (chars / count.max(1)).max(1);
    let target_lines = (target_chars / average).max(2);
    if count <= target_lines {
        return text.to_owned();
    }
    let first = usize::try_from(target_lines * 7 / 10).unwrap_or(usize::MAX);
    let last = usize::try_from(target_lines)
        .unwrap_or(usize::MAX)
        .saturating_sub(first);
    let head = lines.iter().take(first).copied().collect::<Vec<_>>();
    let tail_from = lines.len().saturating_sub(last);
    let tail = lines.iter().skip(tail_from).copied().collect::<Vec<_>>();
    format!(
        "{}\n...[truncated for context window]...\n{}",
        head.join("\n"),
        tail.join("\n")
    )
}

static KEY_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"(?m)^#\s*(\S+\.\w+)",
        r"(?m)^//\s*(\S+\.\w+)",
        r"(?m)^File:\s*(\S+)",
        r"(?m)^---\s*(\S+\.\w+)",
        r"`(\S+\.\w{1,5})`",
    ]
    .into_iter()
    .filter_map(|pattern| Regex::new(pattern).ok())
    .collect()
});

static CODE_KEYWORDS: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"\b(?:def |function |class |import |from |require\(|#include|fn |func |const |let |var |public |private |static )\b",
    )
    .ok()
});

/// A readable key for a message: the file name its text starts with, else `message_<index>`, made
/// unique among `used`.
pub fn extract_key(text: &str, fallback_index: usize, used: &mut BTreeSet<String>) -> String {
    let head: String = text.chars().take(KEY_SEARCH_CHARS).collect();
    let found = KEY_PATTERNS.iter().find_map(|pattern| {
        let path = pattern.captures(&head)?.get(1)?.as_str();
        path.rsplit('/').next().map(str::to_owned)
    });
    let base = found
        .map(|key| {
            key.chars()
                .filter(|c| !c.is_control())
                .take(KEY_MAX_CHARS)
                .collect::<String>()
        })
        .filter(|key| !key.is_empty())
        .unwrap_or_else(|| format!("message_{fallback_index}"));
    let mut key = base.clone();
    let mut counter = 2u32;
    while used.contains(&key) {
        key = format!("{base}_{counter}");
        counter += 1;
    }
    used.insert(key.clone());
    key
}

/// `code`, `json` or `text`.
pub fn content_type(text: &str) -> &'static str {
    let stripped = text.trim();
    if stripped.is_empty() {
        return "text";
    }
    if stripped.starts_with(['{', '['])
        && serde_json::from_str::<serde_json::Value>(stripped).is_ok()
    {
        return "json";
    }
    let sample: String = stripped.chars().take(TYPE_SAMPLE_CHARS).collect();
    let keywords = CODE_KEYWORDS
        .as_ref()
        .map_or(0, |pattern| pattern.find_iter(&sample).count());
    let lines: Vec<&str> = sample.split('\n').collect();
    let indented = lines
        .iter()
        .filter(|line| {
            (line.starts_with("    ") || line.starts_with('\t')) && !line.trim().is_empty()
        })
        .count();
    if keywords >= 3 || (lines.len() > 5 && indented as f64 > lines.len() as f64 * 0.3) {
        "code"
    } else {
        "text"
    }
}

/// The text a stub message carries. It names the key and the shape of the content, never the
/// content itself.
pub fn stub_text(key: &str, text: &str) -> String {
    let lines = text.matches('\n').count() + 1;
    format!(
        "[Compressed: {key} \u{2014} {lines} lines, {}. Use {RETRIEVE_TOOL} tool to get full content.]",
        content_type(text)
    )
}
