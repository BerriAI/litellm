//! Response caching policy of one model group (§8.5), stored as `model_groups.cache_policy`
//! JSONB (D27).

pub mod prefix;

use std::num::{NonZeroU16, NonZeroU32};
use std::time::Duration;

use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::ids::ModelGroupId;

const DEFAULT_TTL_S: NonZeroU32 = match NonZeroU32::new(600) {
    Some(ttl) => ttl,
    None => NonZeroU32::MIN,
};

/// The most a similarity threshold can be: cosine similarity 1.0, in thousandths.
const MAX_THRESHOLD_MILLI: u16 = 1000;

/// A similarity threshold in thousandths, `1..=1000` (a threshold of `0` would let every
/// question hit). An integer, so that [`CachePolicy`] stays `Copy` and `Eq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "u16", into = "u16")]
pub struct ThresholdMilli(NonZeroU16);

impl ThresholdMilli {
    /// The threshold as a cosine similarity.
    pub fn score(self) -> f32 {
        f32::from(self.0.get()) / f32::from(MAX_THRESHOLD_MILLI)
    }
}

impl TryFrom<u16> for ThresholdMilli {
    type Error = String;

    fn try_from(milli: u16) -> Result<ThresholdMilli, String> {
        match NonZeroU16::new(milli) {
            Some(milli) if milli.get() <= MAX_THRESHOLD_MILLI => Ok(ThresholdMilli(milli)),
            _ => Err(format!(
                "threshold_milli must be between 1 and {MAX_THRESHOLD_MILLI}"
            )),
        }
    }
}

impl From<ThresholdMilli> for u16 {
    fn from(threshold: ThresholdMilli) -> u16 {
        threshold.0.get()
    }
}

/// The semantic layer of a group's cache (§8.5, plan OD-1): a request that is not identical to a
/// cached one but asks nearly the same final question hits when the similarity of the questions
/// reaches `threshold_milli`. There is no default: a group without this section never uses the
/// semantic layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticPolicy {
    pub threshold_milli: ThresholdMilli,
    /// The embedding model group the question is embedded with; billed to the asking team.
    pub embedding_group: ModelGroupId,
}

/// Caching is off unless the group enables it (§8.5). A zero TTL is not representable, so a
/// stored `0` fails to load instead of reaching a cache store (E-T14-1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CachePolicy {
    pub enabled: bool,
    pub ttl_s: NonZeroU32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub semantic: Option<SemanticPolicy>,
    /// Where the gateway puts provider prompt-cache breakpoints on the requests of this group
    /// that go to a provider with explicit breakpoints (A.3.3 `anthropic_cache_control_hook`).
    pub cache_control_injection_points: Vec<InjectionPoint>,
    /// Place the default breakpoints (the system prompt and the last message) when no points are
    /// configured and the request carries no breakpoint of its own.
    pub auto_cache_control: bool,
}

impl Default for CachePolicy {
    fn default() -> CachePolicy {
        CachePolicy {
            enabled: false,
            ttl_s: DEFAULT_TTL_S,
            semantic: None,
            cache_control_injection_points: Vec::new(),
            auto_cache_control: false,
        }
    }
}

impl CachePolicy {
    /// The TTL of a stored result, `None` when the group does not cache.
    pub fn ttl(&self) -> Option<NonZeroU32> {
        self.enabled.then_some(self.ttl_s)
    }

    /// The semantic layer of a group that caches, `None` when it has none.
    pub fn semantic(&self) -> Option<SemanticPolicy> {
        self.enabled.then_some(self.semantic).flatten()
    }

    /// The points one request is marked with: the configured ones; with none configured, the
    /// defaults when the group asks for them and the request carries no breakpoint of its own
    /// (a client that marks its own breakpoints has a strategy the defaults would clash with).
    /// Configured points are an explicit instruction and are applied beside the client's marks.
    fn points_for(&self, client_marks: usize) -> Cow<'_, [InjectionPoint]> {
        if !self.cache_control_injection_points.is_empty() {
            return Cow::Borrowed(&self.cache_control_injection_points);
        }
        if self.auto_cache_control && client_marks == 0 {
            return Cow::Owned(default_injection_points());
        }
        Cow::Borrowed(&[])
    }
}

/// The most breakpoints Anthropic accepts on one request ("A maximum of 4 blocks with
/// cache_control may be provided").
pub const MAX_CACHE_CONTROL_BLOCKS: usize = 4;

const MESSAGE_ROLES: [&str; 6] = [
    "system",
    "developer",
    "user",
    "assistant",
    "tool",
    "function",
];
const CACHE_CONTROL_KEY: &str = "cache_control";
const BREAKPOINT_KEY: &str = "prompt_cache_breakpoint";
/// OpenAI content part types that take a `prompt_cache_breakpoint`.
const BREAKPOINT_PART_TYPES: [&str; 8] = [
    "text",
    "image",
    "image_url",
    "file",
    "input_audio",
    "input_text",
    "input_image",
    "input_file",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InjectionLocation {
    Message,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarkKind {
    Ephemeral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MarkTtl {
    #[serde(rename = "5m")]
    FiveMinutes,
    #[serde(rename = "1h")]
    OneHour,
}

/// The `cache_control` block placed on a breakpoint of the Anthropic dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheMark {
    #[serde(rename = "type")]
    pub kind: MarkKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl: Option<MarkTtl>,
}

impl Default for CacheMark {
    fn default() -> CacheMark {
        CacheMark {
            kind: MarkKind::Ephemeral,
            ttl: None,
        }
    }
}

impl CacheMark {
    fn to_value(self) -> Value {
        match self.ttl {
            None => json!({ "type": "ephemeral" }),
            Some(MarkTtl::FiveMinutes) => json!({ "type": "ephemeral", "ttl": "5m" }),
            Some(MarkTtl::OneHour) => json!({ "type": "ephemeral", "ttl": "1h" }),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawInjectionPoint {
    location: InjectionLocation,
    role: Option<String>,
    index: Option<i32>,
    control: Option<CacheMark>,
}

/// One place a breakpoint goes: the messages with a role, or the message at an index (negative
/// counts from the end). When both are set the index wins. A point names a target or it does not
/// load; `tool_config` points are not accepted (nothing here builds a Bedrock converse request).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawInjectionPoint")]
pub struct InjectionPoint {
    pub location: InjectionLocation,
    pub role: Option<String>,
    pub index: Option<i32>,
    pub control: CacheMark,
}

impl TryFrom<RawInjectionPoint> for InjectionPoint {
    type Error = String;

    fn try_from(raw: RawInjectionPoint) -> Result<InjectionPoint, String> {
        if raw.role.is_none() && raw.index.is_none() {
            return Err("an injection point names a `role` or an `index`".to_owned());
        }
        if let Some(role) = &raw.role
            && !MESSAGE_ROLES.contains(&role.as_str())
        {
            return Err(format!("`{role}` is not a message role"));
        }
        Ok(InjectionPoint {
            location: raw.location,
            role: raw.role,
            index: raw.index,
            control: raw.control.unwrap_or_default(),
        })
    }
}

/// The points of `auto_cache_control`: the system prompt and the last message.
fn default_injection_points() -> Vec<InjectionPoint> {
    vec![
        InjectionPoint {
            location: InjectionLocation::Message,
            role: Some("system".to_owned()),
            index: None,
            control: CacheMark::default(),
        },
        InjectionPoint {
            location: InjectionLocation::Message,
            role: None,
            index: Some(-1),
            control: CacheMark::default(),
        },
    ]
}

/// How a breakpoint is written on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakpointDialect {
    /// `cache_control` on a content block (Anthropic).
    Anthropic,
    /// `prompt_cache_breakpoint` on a content part (OpenAI).
    OpenAi,
}

/// Whether an OpenAI model takes `prompt_cache_breakpoint`: `gpt-5.6` and later, not the o-series
/// and not a fine-tune.
pub fn openai_takes_breakpoint(model: &str) -> bool {
    let bare = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    let Some(version) = bare.strip_prefix("gpt-") else {
        return false;
    };
    let digits = |text: &str| -> (Option<u32>, usize) {
        let end = text
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(text.len());
        (text[..end].parse().ok(), end)
    };
    let (major, used) = digits(version);
    let Some(major) = major else {
        return false;
    };
    let minor = version[used..]
        .strip_prefix('.')
        .and_then(|rest| digits(rest).0)
        .unwrap_or(0);
    (major, minor) >= (5, 6)
}

/// The breakpoints of the request outside its messages and system prompt that the provider cap
/// still counts: a tool carries its mark at the top level or under `function`.
pub fn tool_marks(tools: &[Value]) -> usize {
    tools
        .iter()
        .filter(|tool| {
            carries_breakpoint(tool) || tool.get("function").is_some_and(carries_breakpoint)
        })
        .count()
}

fn is_set(value: Option<&Value>) -> bool {
    value.is_some_and(|value| !value.is_null())
}

fn carries_breakpoint(value: &Value) -> bool {
    is_set(value.get(CACHE_CONTROL_KEY)) || is_set(value.get(BREAKPOINT_KEY))
}

fn blocks_with_breakpoint(blocks: Option<&Value>) -> usize {
    blocks.and_then(Value::as_array).map_or(0, |blocks| {
        blocks.iter().filter(|b| carries_breakpoint(b)).count()
    })
}

/// The breakpoints one message carries: its own, those of its content blocks and of its tool calls.
fn message_marks(message: &Value) -> usize {
    let calls = message
        .get("tool_calls")
        .and_then(Value::as_array)
        .map_or(0, |calls| {
            calls
                .iter()
                .filter(|call| is_set(call.get(CACHE_CONTROL_KEY)))
                .count()
        });
    usize::from(carries_breakpoint(message))
        + blocks_with_breakpoint(message.get("content"))
        + calls
}

fn request_marks(messages: &[Value], system: Option<&Value>) -> usize {
    messages.iter().map(message_marks).sum::<usize>() + blocks_with_breakpoint(system)
}

/// The request a group's breakpoints are placed on.
pub struct Marking<'a> {
    pub messages: &'a mut [Value],
    /// The system prompt of a request that carries it apart from its messages (`/v1/messages`).
    pub system: Option<&'a mut Value>,
    /// The client's breakpoints outside messages and system: tools, top-level `cache_control`.
    pub external: usize,
    pub dialect: BreakpointDialect,
}

impl CachePolicy {
    /// Puts the group's breakpoints on `request` and returns how many it added. A breakpoint the
    /// client placed is counted against the provider cap and never overwritten; the points are
    /// honoured in configuration order, so earlier ones win when slots are scarce.
    pub fn inject_cache_control(&self, request: Marking<'_>) -> usize {
        let Marking {
            messages,
            mut system,
            external,
            dialect,
        } = request;
        let reserved = match dialect {
            BreakpointDialect::Anthropic => external,
            BreakpointDialect::OpenAi => 0,
        };
        let before = request_marks(messages, system.as_deref());
        let points = self.points_for(before + external);
        if points.is_empty() {
            return 0;
        }
        let budget = MAX_CACHE_CONTROL_BLOCKS.saturating_sub(reserved);
        let (system_points, message_points): (Vec<_>, Vec<_>) = points
            .iter()
            .partition(|point| system.is_some() && point.role.as_deref() == Some("system"));
        if let (Some(system), Some(point)) = (system.as_deref_mut(), system_points.first())
            && before < budget
            && blocks_with_breakpoint(Some(&*system)) == 0
        {
            mark_system(system, point.control, dialect);
        }
        let used = request_marks(messages, system.as_deref());
        mark_messages(messages, &message_points, budget, used, dialect);
        request_marks(messages, system.as_deref()).saturating_sub(before)
    }
}

fn mark_messages(
    messages: &mut [Value],
    points: &[&InjectionPoint],
    budget: usize,
    system_and_message_marks: usize,
    dialect: BreakpointDialect,
) {
    let mut used = system_and_message_marks;
    for point in points {
        for target in target_indices(point, messages) {
            if used >= budget {
                return;
            }
            let Some(message) = messages.get_mut(target) else {
                continue;
            };
            if message_marks(message) > 0 {
                continue;
            }
            mark_message(message, point.control, dialect);
            if message_marks(message) > 0 {
                used += 1;
            }
        }
        if used >= budget {
            return;
        }
    }
}

/// The messages a point names; an index out of range names none.
fn target_indices(point: &InjectionPoint, messages: &[Value]) -> Vec<usize> {
    if let Some(index) = point.index {
        let len = i64::try_from(messages.len()).unwrap_or(i64::MAX);
        let index = i64::from(index);
        let index = if index < 0 { index + len } else { index };
        return usize::try_from(index)
            .ok()
            .filter(|index| *index < messages.len())
            .into_iter()
            .collect();
    }
    messages
        .iter()
        .enumerate()
        .filter(|(_, message)| message.get("role").and_then(Value::as_str) == point.role.as_deref())
        .map(|(index, _)| index)
        .collect()
}

fn breakpoint_entry(control: CacheMark, dialect: BreakpointDialect) -> (&'static str, Value) {
    match dialect {
        BreakpointDialect::Anthropic => (CACHE_CONTROL_KEY, control.to_value()),
        BreakpointDialect::OpenAi => (BREAKPOINT_KEY, json!({ "mode": "explicit" })),
    }
}

/// Whether a content block may carry the breakpoint: Claude takes it on any block but thinking;
/// OpenAI on the part types it lists.
fn accepts_breakpoint(block: &Value, dialect: BreakpointDialect) -> bool {
    let Some(kind) = block
        .as_object()
        .map(|b| b.get("type").and_then(Value::as_str))
    else {
        return false;
    };
    match dialect {
        BreakpointDialect::Anthropic => !matches!(kind, Some("thinking" | "redacted_thinking")),
        BreakpointDialect::OpenAi => kind.is_some_and(|kind| BREAKPOINT_PART_TYPES.contains(&kind)),
    }
}

/// Marks the last block of the message that takes a breakpoint; text content becomes one text
/// block. A message with no content, or an assistant message under the OpenAI dialect, is left.
fn mark_message(message: &mut Value, control: CacheMark, dialect: BreakpointDialect) {
    if dialect == BreakpointDialect::OpenAi
        && message.get("role").and_then(Value::as_str) == Some("assistant")
    {
        return;
    }
    let (key, mark) = breakpoint_entry(control, dialect);
    let Some(content) = message.get_mut("content") else {
        return;
    };
    mark_content(content, key, mark, dialect);
}

fn mark_content(content: &mut Value, key: &str, mark: Value, dialect: BreakpointDialect) {
    match content {
        Value::String(text) => {
            *content = json!([{ "type": "text", "text": text, key: mark }]);
        }
        Value::Array(blocks) => {
            if let Some(block) = blocks
                .iter_mut()
                .rev()
                .find(|block| accepts_breakpoint(block, dialect))
                && let Some(block) = block.as_object_mut()
            {
                block.insert(key.to_owned(), mark);
            }
        }
        _ => {}
    }
}

/// Marks the system prompt of a `/v1/messages` request: a string becomes one text block, a block
/// list is marked on its last block.
fn mark_system(system: &mut Value, control: CacheMark, dialect: BreakpointDialect) {
    let (key, mark) = breakpoint_entry(control, dialect);
    if let Value::Array(blocks) = &*system
        && blocks.last().is_none_or(|block| !block.is_object())
    {
        return;
    }
    mark_content(system, key, mark, BreakpointDialect::Anthropic);
}

/// How long the organization and the team allow request data to be kept; `None` is no limit.
/// The data source is P9's retention fields (plan Task 45b, E-T45-1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetentionLimits {
    pub org: Option<Duration>,
    pub team: Option<Duration>,
}

/// The lifetime of a cache entry written under `limits` (§8.5): the shortest of the configured
/// TTL and the retention limits. A zero lifetime means nothing is written, `None`.
pub fn cache_ttl(configured: Duration, limits: &RetentionLimits) -> Option<Duration> {
    let kept = [limits.org, limits.team]
        .into_iter()
        .flatten()
        .fold(configured, Duration::min);
    (!kept.is_zero()).then_some(kept)
}
