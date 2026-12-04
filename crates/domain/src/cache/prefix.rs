//! Anthropic prompt-cache prefix observations (§8.3 affinity slot, §8.23 cost optimisation).
//!
//! A request's one `cache_control` breakpoint ends a prefix. The prefix is fingerprinted by
//! chaining a keyed digest over every block up to the breakpoint (tools, system, messages in the
//! order Anthropic builds the cache key), so the fingerprint says "same prefix" without the
//! prompt ever being stored. The lookup fingerprints are the earlier block boundaries Anthropic
//! also checks for a hit. Only a request shape whose breakpoint position and lifetime are certain
//! is fingerprinted; anything else yields no prefix (unknown cache state, never a guess).

use std::time::Duration;

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::Sha256;

/// The blocks of one message, each with the lifetime of its breakpoint if it has one.
type MessageBlocks = Vec<(Value, Option<u32>)>;

/// A request-level field name and the check its value has to pass.
type RequestFieldCheck = (&'static str, fn(&Value) -> bool);

/// How long a stored observation outlives its expiry: stale evidence stays readable for a day.
pub const OBSERVATION_RETENTION: Duration = Duration::from_secs(86_400);

/// Block groups before a breakpoint that Anthropic checks for an earlier cache entry.
const LOOKBACK_GROUPS: usize = 20;
const TTL_5M: u32 = 300;
const TTL_1H: u32 = 3600;
const FINGERPRINT_CONTEXT: &str = "native-cache-prefix-v2";

/// The top-level request fields a fingerprinted request may carry; any other field (thinking,
/// tool choice, a top-level breakpoint) changes what the cache keys on and is not modelled.
const REQUEST_KEYS: [&str; 11] = [
    "model",
    "max_tokens",
    "stream",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "metadata",
    "messages",
    "system",
    "tools",
];

/// The prefix a request's single breakpoint ends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptPrefix {
    /// Lowercase hex keyed digest of the prefix and its lifetime.
    pub fingerprint: String,
    /// The fingerprints to look an observation up by: `fingerprint` first, then the earlier
    /// block boundaries, newest first.
    pub lookup: Vec<String>,
    /// The breakpoint's cache lifetime: 300 (5m) or 3600 (1h).
    pub ttl_seconds: u32,
}

/// What a provider reported about a cache prefix: the stored record (no prompt text).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheObservation {
    pub fingerprint: String,
    pub cached_tokens: u64,
    pub observed_at_ms: i64,
    pub expires_at_ms: i64,
}

impl CacheObservation {
    pub fn live_at(&self, now_ms: i64) -> bool {
        self.expires_at_ms > now_ms
    }
}

/// The cache-relevant token counts of one successful call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObservedUsage {
    /// Every input token: uncached, cache reads and cache writes.
    pub input_total: u64,
    pub cache_read: u64,
    pub cache_write_5m: u64,
    pub cache_write_1h: u64,
}

struct Digester<'a>(&'a [u8]);

impl Digester<'_> {
    fn of(&self, value: &Value) -> Option<String> {
        let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(self.0).ok()?;
        mac.update(&serde_json::to_vec(value).ok()?);
        Some(hex::encode(mac.finalize().into_bytes()))
    }
}

struct Position {
    section: &'static str,
    message_index: i64,
    role: String,
    block: Value,
    ttl: Option<u32>,
}

impl Position {
    fn group(&self, index: usize) -> (&'static str, i64, String) {
        let kind = self.block.get("type").and_then(Value::as_str);
        let third = match kind {
            Some(kind @ ("tool_use" | "tool_result")) => kind.to_owned(),
            _ => index.to_string(),
        };
        (self.section, self.message_index, third)
    }
}

/// The prefix `body`, a native Anthropic messages request, caches up to its one breakpoint,
/// fingerprinted under `key`; `None` when the request is not a shape this models (no breakpoint
/// or several, thinking, tool choice, images, system or tool breakpoints) or is malformed.
pub fn prompt_prefix(body: &Value, key: &[u8; 32]) -> Option<PromptPrefix> {
    let positions = positions(body)?;
    let mut marked = positions
        .iter()
        .enumerate()
        .filter_map(|(index, position)| position.ttl.map(|ttl| (index, ttl)));
    let (index, ttl) = marked.next()?;
    if marked.next().is_some() {
        return None;
    }
    let digest = Digester(key);
    let hashes = chain_hashes(&digest, &positions, &json!({}), &Value::Null)?;
    let entry = |at: usize| entry_fingerprint(&digest, hashes.get(at)?, ttl);
    let lookup = lookback(&groups(&positions), index)
        .into_iter()
        .map(entry)
        .collect::<Option<Vec<_>>>()?;
    Some(PromptPrefix {
        fingerprint: entry(index)?,
        lookup,
        ttl_seconds: ttl,
    })
}

/// The chained digest at every position: each block's own digest folded into the digest of
/// everything before it, starting from the digest of the request `settings` that change what the
/// cache keys on. `tool_choice` joins the digest of every message block.
fn chain_hashes(
    digest: &Digester,
    positions: &[Position],
    settings: &Value,
    tool_choice: &Value,
) -> Option<Vec<String>> {
    let no_choice = Value::Null;
    let mut hashes = Vec::with_capacity(positions.len());
    let mut chain = digest.of(settings)?;
    for position in positions {
        let choice = if position.section == "messages" {
            tool_choice
        } else {
            &no_choice
        };
        let current = digest.of(&json!([
            position.section,
            position.message_index,
            position.role,
            position.block,
            choice
        ]))?;
        chain = digest.of(&json!([chain, current]))?;
        hashes.push(chain.clone());
    }
    Some(hashes)
}

/// The fingerprint of the cache entry a breakpoint of lifetime `ttl` writes at a chained `hash`.
fn entry_fingerprint(digest: &Digester, hash: &str, ttl: u32) -> Option<String> {
    digest.of(&json!([FINGERPRINT_CONTEXT, hash, ttl]))
}

/// The positions Anthropic checks for an earlier entry when the breakpoint ends at `index`: the
/// last `LOOKBACK_GROUPS` block groups that start at or before it, newest first.
fn lookback(groups: &[Vec<usize>], index: usize) -> Vec<usize> {
    let reachable: Vec<&Vec<usize>> = groups
        .iter()
        .filter(|group| group.first().is_some_and(|first| *first <= index))
        .collect();
    let recent = reachable
        .get(reachable.len().saturating_sub(LOOKBACK_GROUPS)..)
        .unwrap_or_default();
    recent
        .iter()
        .rev()
        .flat_map(|group| group.iter().rev().filter(|earlier| **earlier <= index))
        .copied()
        .collect()
}

fn groups(positions: &[Position]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut last = None;
    for (index, position) in positions.iter().enumerate() {
        let group = position.group(index);
        match (last.as_ref() == Some(&group), groups.last_mut()) {
            (true, Some(current)) => current.push(index),
            _ => groups.push(vec![index]),
        }
        last = Some(group);
    }
    groups
}

fn positions(body: &Value) -> Option<Vec<Position>> {
    let request = body.as_object()?;
    if request
        .keys()
        .any(|key| !REQUEST_KEYS.contains(&key.as_str()))
    {
        return None;
    }
    let messages = request
        .get("messages")?
        .as_array()
        .filter(|messages| !messages.is_empty())?;
    let mut positions = Vec::new();
    if let Some(tools) = request.get("tools").filter(|tools| !tools.is_null()) {
        for tool in tools.as_array()? {
            valid_tool(tool)?;
            positions.push(Position {
                section: "tools",
                message_index: -1,
                role: String::new(),
                block: tool.clone(),
                ttl: None,
            });
        }
    }
    match request.get("system") {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => {
            positions.push(system_position(json!({"type": "text", "text": text})));
        }
        Some(Value::Array(blocks)) => {
            for block in blocks {
                valid_result_text(block)?;
                positions.push(system_position(block.clone()));
            }
        }
        Some(_) => return None,
    }
    for (index, message) in messages.iter().enumerate() {
        let (role, blocks) = message_blocks(message)?;
        for (block, ttl) in blocks {
            positions.push(Position {
                section: "messages",
                message_index: i64::try_from(index).ok()?,
                role: role.to_owned(),
                block,
                ttl,
            });
        }
    }
    Some(positions)
}

fn system_position(block: Value) -> Position {
    Position {
        section: "system",
        message_index: -1,
        role: String::new(),
        block,
        ttl: None,
    }
}

fn only_keys(object: &Map<String, Value>, allowed: &[&str]) -> Option<()> {
    object
        .keys()
        .all(|key| allowed.contains(&key.as_str()))
        .then_some(())
}

fn non_empty(value: Option<&Value>) -> Option<&str> {
    value?.as_str().filter(|text| !text.is_empty())
}

fn non_blank(value: Option<&Value>) -> Option<&str> {
    value?.as_str().filter(|text| !text.trim().is_empty())
}

fn optional_of(value: Option<&Value>, accepts: fn(&Value) -> bool) -> bool {
    value.is_none_or(|value| value.is_null() || accepts(value))
}

fn valid_tool(tool: &Value) -> Option<()> {
    let tool = tool.as_object()?;
    only_keys(tool, &["name", "description", "input_schema", "type"])?;
    non_empty(tool.get("name"))?;
    tool.get("input_schema")?.as_object()?;
    optional_of(tool.get("description"), Value::is_string).then_some(())?;
    optional_of(tool.get("type"), |kind| kind.as_str() == Some("custom")).then_some(())
}

fn valid_result_text(block: &Value) -> Option<()> {
    let block = block.as_object()?;
    only_keys(block, &["type", "text"])?;
    (block.get("type")?.as_str()? == "text").then_some(())?;
    block.get("text")?.as_str().map(drop)
}

/// The role and the blocks of one message, each with the lifetime of its breakpoint if it has one.
fn message_blocks(message: &Value) -> Option<(&str, MessageBlocks)> {
    let message = message.as_object()?;
    only_keys(message, &["role", "content"])?;
    let role = message
        .get("role")?
        .as_str()
        .filter(|role| matches!(*role, "user" | "assistant"))?;
    match message.get("content")? {
        Value::String(text) if !text.trim().is_empty() => {
            Some((role, vec![(json!({"type": "text", "text": text}), None)]))
        }
        Value::Array(blocks) => {
            let blocks = blocks
                .iter()
                .map(block_with_ttl)
                .collect::<Option<Vec<_>>>()?;
            Some((role, blocks))
        }
        _ => None,
    }
}

fn block_with_ttl(block: &Value) -> Option<(Value, Option<u32>)> {
    let object = block.as_object()?;
    match object.get("type")?.as_str()? {
        "text" => {
            only_keys(object, &["type", "text", "cache_control"])?;
            non_blank(object.get("text"))?;
        }
        "tool_use" => {
            only_keys(object, &["type", "id", "name", "input", "cache_control"])?;
            non_empty(object.get("id"))?;
            non_empty(object.get("name"))?;
            object.get("input")?.as_object()?;
        }
        "tool_result" => {
            only_keys(
                object,
                &[
                    "type",
                    "tool_use_id",
                    "content",
                    "is_error",
                    "cache_control",
                ],
            )?;
            non_empty(object.get("tool_use_id"))?;
            match object.get("content")? {
                Value::String(_) => {}
                Value::Array(parts) => parts.iter().try_for_each(valid_result_text)?,
                _ => return None,
            }
            optional_of(object.get("is_error"), Value::is_boolean).then_some(())?;
        }
        _ => return None,
    }
    let ttl = match object.get("cache_control") {
        None | Some(Value::Null) => None,
        Some(control) => Some(control_ttl(control)?),
    };
    Some((without_control(object), ttl))
}

/// `object` without its `cache_control` marker: the block as the cache key sees it.
fn without_control(object: &Map<String, Value>) -> Value {
    Value::Object(
        object
            .iter()
            .filter(|(key, _)| key.as_str() != "cache_control")
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
    )
}

fn control_ttl(control: &Value) -> Option<u32> {
    let control = control.as_object()?;
    only_keys(control, &["type", "ttl"])?;
    (control.get("type")?.as_str()? == "ephemeral").then_some(())?;
    match control.get("ttl") {
        None | Some(Value::Null) => Some(TTL_5M),
        Some(Value::String(ttl)) if ttl == "5m" => Some(TTL_5M),
        Some(Value::String(ttl)) if ttl == "1h" => Some(TTL_1H),
        Some(_) => None,
    }
}

/// The top-level request fields a cache plan accepts: the single-breakpoint fields and the ones a
/// plan models beside them (a top-level breakpoint, thinking, tool choice, output config, speed,
/// service tier). Any other field changes what the cache keys on and is not modelled.
const PLAN_REQUEST_KEYS: [&str; 17] = [
    "model",
    "max_tokens",
    "stream",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "metadata",
    "messages",
    "system",
    "tools",
    "cache_control",
    "thinking",
    "tool_choice",
    "output_config",
    "speed",
    "service_tier",
];

/// The request fields a token count reads besides the prompt blocks.
const COUNT_OPTIONS: [&str; 3] = ["thinking", "tool_choice", "output_config"];

/// The request fields that change the digest of every block after them.
const SETTINGS: [&str; 3] = ["thinking", "output_config", "speed"];

/// Breakpoints a request may carry.
const MAX_BREAKPOINTS: usize = 4;

/// Why a request has no usable cache plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanRefusal {
    UnsupportedPromptShape,
    ConflictingCacheTtl,
    TooManyCacheBreakpoints,
    InvalidCacheTtlOrder,
    UnsupportedThinkingCacheSemantics,
    TokenCountUnavailable,
    InconsistentPrefixTokenCount,
}

impl PlanRefusal {
    /// The reason as it is stored with a comparison.
    pub fn as_str(self) -> &'static str {
        match self {
            PlanRefusal::UnsupportedPromptShape => "unsupported_prompt_shape",
            PlanRefusal::ConflictingCacheTtl => "conflicting_cache_ttl",
            PlanRefusal::TooManyCacheBreakpoints => "too_many_cache_breakpoints",
            PlanRefusal::InvalidCacheTtlOrder => "invalid_cache_ttl_order",
            PlanRefusal::UnsupportedThinkingCacheSemantics => {
                "unsupported_thinking_cache_semantics"
            }
            PlanRefusal::TokenCountUnavailable => "token_count_unavailable",
            PlanRefusal::InconsistentPrefixTokenCount => "inconsistent_prefix_token_count",
        }
    }
}

/// One breakpoint of a plan: the prefix it ends and the fingerprints a hit is looked up by.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheBoundary {
    /// The keyed digest of the prefix and the breakpoint's lifetime.
    pub fingerprint: String,
    /// The request a token count of the prefix is asked with: the blocks up to the breakpoint
    /// without their markers, with the options a count reads.
    pub prefix_body: Value,
    /// 300 (5m) or 3600 (1h).
    pub ttl_seconds: u32,
    /// `fingerprint` first, then the earlier block boundaries, newest first.
    pub lookback_fingerprints: Vec<String>,
    /// The chained digest of the prefix alone, without the lifetime.
    pub content_fingerprint: String,
    pub lookback_content_fingerprints: Vec<String>,
}

/// Where a request's breakpoints fall, explicit and automatic, in prompt order.
#[derive(Debug, Clone, PartialEq)]
pub struct CachePlan {
    pub full_body: Value,
    pub breakpoints: Vec<CacheBoundary>,
    thinking: bool,
}

impl CachePlan {
    /// Whether the prompt carries thinking blocks, whose cache semantics depend on the model.
    pub fn has_thinking(&self) -> bool {
        self.thinking
    }

    /// The plan with the token counts of the whole request (`total`) and of each breakpoint's
    /// prefix (`prefixes`, in breakpoint order). A count the provider did not give makes the plan
    /// unusable, never zero; prefix counts must not shrink toward the total.
    pub fn counted(
        &self,
        total: Option<u64>,
        prefixes: &[Option<u64>],
    ) -> Result<CountedCachePlan, PlanRefusal> {
        let total = total.ok_or(PlanRefusal::TokenCountUnavailable)?;
        if prefixes.len() != self.breakpoints.len() {
            return Err(PlanRefusal::TokenCountUnavailable);
        }
        let known = prefixes
            .iter()
            .map(|count| count.ok_or(PlanRefusal::TokenCountUnavailable))
            .collect::<Result<Vec<u64>, _>>()?;
        let ends = known.iter().skip(1).copied().chain([total]);
        if known
            .iter()
            .zip(ends)
            .any(|(first, second)| *first > second)
        {
            return Err(PlanRefusal::InconsistentPrefixTokenCount);
        }
        Ok(CountedCachePlan {
            total_tokens: total,
            breakpoints: self
                .breakpoints
                .iter()
                .zip(known)
                .map(|(boundary, prefix_tokens)| CountedBreakpoint {
                    fingerprint: boundary.fingerprint.clone(),
                    ttl_seconds: boundary.ttl_seconds,
                    prefix_tokens,
                    lookback_fingerprints: boundary.lookback_fingerprints.clone(),
                    content_fingerprint: boundary.content_fingerprint.clone(),
                    lookback_content_fingerprints: boundary.lookback_content_fingerprints.clone(),
                })
                .collect(),
        })
    }
}

/// A breakpoint with the input tokens of the prefix it ends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CountedBreakpoint {
    pub fingerprint: String,
    pub ttl_seconds: u32,
    pub prefix_tokens: u64,
    pub lookback_fingerprints: Vec<String>,
    pub content_fingerprint: String,
    pub lookback_content_fingerprints: Vec<String>,
}

/// A plan with the input tokens of the whole request and of every prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CountedCachePlan {
    pub total_tokens: u64,
    pub breakpoints: Vec<CountedBreakpoint>,
}

/// The breakpoints of `body`, a native Anthropic messages request, fingerprinted under `key`:
/// every block carrying `cache_control` (tools, system and message blocks) and, for a top-level
/// `cache_control`, the last block that can be cached. At most four, the lifetimes never rising
/// along the prompt, a top-level marker never contradicting the marker of the block it lands on.
pub fn cache_plan(body: &Value, key: &[u8; 32]) -> Result<CachePlan, PlanRefusal> {
    let shape = PlanRefusal::UnsupportedPromptShape;
    let request = body.as_object().ok_or(shape)?;
    let top_level = plan_request(request).ok_or(shape)?;
    let positions = plan_positions(request).ok_or(shape)?;
    let explicit: Vec<(usize, u32)> = positions
        .iter()
        .enumerate()
        .filter_map(|(index, position)| position.ttl.map(|ttl| (index, ttl)))
        .collect();
    let automatic_at = positions.iter().rposition(cacheable);
    let existing = automatic_at.and_then(|at| {
        explicit
            .iter()
            .find(|(index, _)| *index == at)
            .map(|(_, ttl)| *ttl)
    });
    if let (Some(top), Some(on_block)) = (top_level, existing)
        && top != on_block
    {
        return Err(PlanRefusal::ConflictingCacheTtl);
    }
    let mut markers = explicit;
    if let (Some(top), Some(at), None) = (top_level, automatic_at, existing) {
        markers.push((at, top));
    }
    markers.sort_by_key(|(index, _)| *index);
    if markers.len() > MAX_BREAKPOINTS {
        return Err(PlanRefusal::TooManyCacheBreakpoints);
    }
    if markers
        .iter()
        .zip(markers.iter().skip(1))
        .any(|(earlier, later)| earlier.1 < later.1)
    {
        return Err(PlanRefusal::InvalidCacheTtlOrder);
    }
    let settings: Map<String, Value> = SETTINGS
        .iter()
        .filter_map(|name| Some((*name, request.get(*name)?)))
        .filter(|(name, value)| !(*name == "speed" && value.as_str() == Some("standard")))
        .map(|(name, value)| (name.to_owned(), value.clone()))
        .collect();
    let digest = Digester(key);
    let tool_choice = request.get("tool_choice").cloned().unwrap_or(Value::Null);
    let hashes =
        chain_hashes(&digest, &positions, &Value::Object(settings), &tool_choice).ok_or(shape)?;
    let groups = groups(&positions);
    let breakpoints = markers
        .iter()
        .map(|(index, ttl)| {
            let reachable = lookback(&groups, *index);
            Some(CacheBoundary {
                fingerprint: entry_fingerprint(&digest, hashes.get(*index)?, *ttl)?,
                prefix_body: prefix_body(request, &positions, *index),
                ttl_seconds: *ttl,
                lookback_fingerprints: reachable
                    .iter()
                    .map(|earlier| entry_fingerprint(&digest, hashes.get(*earlier)?, *ttl))
                    .collect::<Option<Vec<_>>>()?,
                content_fingerprint: hashes.get(*index)?.clone(),
                lookback_content_fingerprints: reachable
                    .iter()
                    .map(|earlier| hashes.get(*earlier).cloned())
                    .collect::<Option<Vec<_>>>()?,
            })
        })
        .collect::<Option<Vec<_>>>()
        .ok_or(shape)?;
    Ok(CachePlan {
        full_body: body.clone(),
        breakpoints,
        thinking: positions
            .iter()
            .any(|position| position.block.get("type").and_then(Value::as_str) == Some("thinking")),
    })
}

/// Whether a block can end a cached prefix: thinking blocks and blank text cannot.
fn cacheable(position: &Position) -> bool {
    match position.block.get("type").and_then(Value::as_str) {
        Some("thinking") => false,
        Some("text") => position
            .block
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|text| !text.trim().is_empty()),
        _ => true,
    }
}

/// The request `positions` end at `last`, as a token count is asked for: the options a count
/// reads, the tools and system blocks up to it, and the messages up to it.
fn prefix_body(request: &Map<String, Value>, positions: &[Position], last: usize) -> Value {
    let prefix = positions.get(..=last).unwrap_or(positions);
    let mut body = Map::new();
    for name in COUNT_OPTIONS {
        if let Some(value) = request.get(name) {
            body.insert(name.to_owned(), value.clone());
        }
    }
    for section in ["tools", "system"] {
        let blocks: Vec<Value> = prefix
            .iter()
            .filter(|position| position.section == section)
            .map(|position| position.block.clone())
            .collect();
        if !blocks.is_empty() {
            body.insert(section.to_owned(), Value::Array(blocks));
        }
    }
    let mut messages: Vec<Value> = Vec::new();
    let mut current = None;
    for position in prefix.iter().filter(|p| p.section == "messages") {
        if current != Some(position.message_index) {
            messages.push(json!({"role": position.role, "content": []}));
            current = Some(position.message_index);
        }
        if let Some(content) = messages
            .last_mut()
            .and_then(|message| message.get_mut("content"))
            .and_then(Value::as_array_mut)
        {
            content.push(position.block.clone());
        }
    }
    body.insert("messages".to_owned(), Value::Array(messages));
    Value::Object(body)
}

fn is_integer(value: &Value) -> bool {
    value.is_i64() || value.is_u64()
}

/// Checks the request-level fields of a plan and returns the lifetime of the top-level
/// breakpoint, `Some(None)` for none; `None` for a request this does not model.
fn plan_request(request: &Map<String, Value>) -> Option<Option<u32>> {
    only_keys(request, &PLAN_REQUEST_KEYS)?;
    let present = |name: &str| request.get(name).filter(|value| !value.is_null());
    let checks: [RequestFieldCheck; 10] = [
        ("model", Value::is_string),
        ("stream", Value::is_boolean),
        ("max_tokens", is_integer),
        ("top_k", is_integer),
        ("temperature", Value::is_number),
        ("top_p", Value::is_number),
        ("metadata", Value::is_object),
        ("thinking", Value::is_object),
        ("tool_choice", Value::is_object),
        ("output_config", Value::is_object),
    ];
    let ok = checks
        .iter()
        .all(|(name, accepts)| present(name).is_none_or(accepts));
    let stops = present("stop_sequences").is_none_or(|stops| {
        stops
            .as_array()
            .is_some_and(|all| all.iter().all(Value::is_string))
    });
    let speed = present("speed").is_none_or(|v| matches!(v.as_str(), Some("fast" | "standard")));
    let tier = present("service_tier")
        .is_none_or(|v| matches!(v.as_str(), Some("auto" | "standard_only")));
    (ok && stops && speed && tier).then_some(())?;
    match present("cache_control") {
        None => Some(None),
        Some(control) => control_ttl(control).map(Some),
    }
}

/// Every block of the prompt in the order the cache key is built (tools, system, messages), with
/// the lifetime of its own breakpoint; `None` for a prompt this does not model.
fn plan_positions(request: &Map<String, Value>) -> Option<Vec<Position>> {
    let messages = request
        .get("messages")?
        .as_array()
        .filter(|messages| !messages.is_empty())?;
    let mut positions = Vec::new();
    if let Some(tools) = request.get("tools").filter(|tools| !tools.is_null()) {
        for tool in tools.as_array()? {
            let (block, ttl) = plan_tool(tool)?;
            positions.push(Position {
                section: "tools",
                message_index: -1,
                role: String::new(),
                block,
                ttl,
            });
        }
    }
    match request.get("system") {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => {
            positions.push(system_position(json!({"type": "text", "text": text})));
        }
        Some(Value::Array(blocks)) => {
            for block in blocks {
                (block.get("type")?.as_str()? == "text").then_some(())?;
                let (block, ttl) = block_with_ttl(block)?;
                positions.push(Position {
                    ttl,
                    ..system_position(block)
                });
            }
        }
        Some(_) => return None,
    }
    for (index, message) in messages.iter().enumerate() {
        let (role, blocks) = plan_message_blocks(message)?;
        for (block, ttl) in blocks {
            positions.push(Position {
                section: "messages",
                message_index: i64::try_from(index).ok()?,
                role: role.to_owned(),
                block,
                ttl,
            });
        }
    }
    Some(positions)
}

/// A tool of a plan: a tool of a single-breakpoint request that may carry a breakpoint itself.
fn plan_tool(tool: &Value) -> Option<(Value, Option<u32>)> {
    let object = tool.as_object()?;
    let stripped = without_control(object);
    valid_tool(&stripped)?;
    Some((stripped, marker_ttl(object.get("cache_control"))?))
}

fn marker_ttl(control: Option<&Value>) -> Option<Option<u32>> {
    match control {
        None | Some(Value::Null) => Some(None),
        Some(control) => control_ttl(control).map(Some),
    }
}

/// The role and blocks of one message of a plan: a system message and thinking blocks are
/// allowed, and a text content may be blank (it is then a block no breakpoint can end at).
fn plan_message_blocks(message: &Value) -> Option<(&str, MessageBlocks)> {
    let message = message.as_object()?;
    only_keys(message, &["role", "content"])?;
    let role = message
        .get("role")?
        .as_str()
        .filter(|role| matches!(*role, "user" | "assistant" | "system"))?;
    match message.get("content")? {
        Value::String(text) => Some((role, vec![(json!({"type": "text", "text": text}), None)])),
        Value::Array(blocks) => {
            let blocks = blocks.iter().map(plan_block).collect::<Option<Vec<_>>>()?;
            Some((role, blocks))
        }
        _ => None,
    }
}

fn plan_block(block: &Value) -> Option<(Value, Option<u32>)> {
    let object = block.as_object()?;
    if object.get("type")?.as_str()? != "thinking" {
        return block_with_ttl(block);
    }
    only_keys(object, &["type", "thinking", "signature"])?;
    object.get("thinking")?.as_str()?;
    non_empty(object.get("signature"))?;
    Some((block.clone(), None))
}

/// The observation a successful call proves, `None` when it proves none: no cached tokens, more
/// cached tokens than input, a cache write of the other lifetime than the breakpoint asked, or a
/// start after `now_ms`. A call that only read the cache (no write) is recorded only when it
/// confirms `previous`, the stored observation of the same prefix, so a read of an entry written
/// under another prefix never extends this one. `times` is `(started_ms, now_ms)`.
pub fn observation_to_record(
    prefix: &PromptPrefix,
    usage: ObservedUsage,
    (started_ms, now_ms): (i64, i64),
    previous: Option<&CacheObservation>,
) -> Option<CacheObservation> {
    let created = usage.cache_write_5m.saturating_add(usage.cache_write_1h);
    let cached = usage.cache_read.saturating_add(created);
    if cached == 0 || cached > usage.input_total || started_ms > now_ms {
        return None;
    }
    if (prefix.ttl_seconds == TTL_5M && usage.cache_write_1h > 0)
        || (prefix.ttl_seconds == TTL_1H && usage.cache_write_5m > 0)
    {
        return None;
    }
    let confirms = previous.is_some_and(|stored| {
        stored.fingerprint == prefix.fingerprint && stored.cached_tokens == cached
    });
    if created == 0 && !confirms {
        return None;
    }
    let lifetime = i64::from(prefix.ttl_seconds).checked_mul(1000)?;
    Some(CacheObservation {
        fingerprint: prefix.fingerprint.clone(),
        cached_tokens: cached,
        observed_at_ms: now_ms,
        expires_at_ms: started_ms.checked_add(lifetime)?,
    })
}

/// The observation to predict from: the first unexpired one in lookup order (the exact prefix,
/// then the earlier boundaries); an expired observation predicts nothing.
pub fn live_observation(
    found: &[Option<CacheObservation>],
    now_ms: i64,
) -> Option<&CacheObservation> {
    found
        .iter()
        .flatten()
        .find(|observation| observation.live_at(now_ms))
}
