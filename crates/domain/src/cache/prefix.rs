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
    let mut hashes = Vec::with_capacity(positions.len());
    let mut chain = digest.of(&json!({}))?;
    for position in &positions {
        let current = digest.of(&json!([
            position.section,
            position.message_index,
            position.role,
            position.block,
            Value::Null
        ]))?;
        chain = digest.of(&json!([chain, current]))?;
        hashes.push(chain.clone());
    }
    let entry = |at: usize| digest.of(&json!([FINGERPRINT_CONTEXT, hashes.get(at)?, ttl]));
    let groups = groups(&positions);
    let reachable: Vec<&Vec<usize>> = groups
        .iter()
        .filter(|group| group.first().is_some_and(|first| *first <= index))
        .collect();
    let recent = reachable
        .get(reachable.len().saturating_sub(LOOKBACK_GROUPS)..)
        .unwrap_or_default();
    let lookup = recent
        .iter()
        .rev()
        .flat_map(|group| group.iter().rev().filter(|earlier| **earlier <= index))
        .map(|earlier| entry(*earlier))
        .collect::<Option<Vec<_>>>()?;
    Some(PromptPrefix {
        fingerprint: entry(index)?,
        lookup,
        ttl_seconds: ttl,
    })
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
fn message_blocks(message: &Value) -> Option<(&str, Vec<(Value, Option<u32>)>)> {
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
    let stripped = object
        .iter()
        .filter(|(key, _)| key.as_str() != "cache_control")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    Some((Value::Object(stripped), ttl))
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
