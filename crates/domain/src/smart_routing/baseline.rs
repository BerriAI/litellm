//! The baseline request of the autorouter savings comparison (§8.24.7), ported from
//! `litellm/router_strategy/auto_router/baseline_request.py` and the scope and digest rules of
//! `litellm/proxy/hooks/autorouter_baseline_cache.py`. To price what a session would have cost on
//! the baseline model the gateway projects the request the baseline would have received. Only
//! request parameters are captured, never message content outside the `messages` of an
//! `extra_body` envelope, the capture is bounded, and what is stored about a comparison is a
//! digest and counts.

use crate::cache::prefix::CountedCachePlan;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

pub const MAX_BYTES: u64 = 4 * 1024 * 1024;
pub const MAX_NODES: u64 = 32_768;
pub const MAX_DEPTH: usize = 32;
/// The scope key of a comparison is this prefix and a digest.
pub const SCOPE_PREFIX: &str = "autorouter-baseline:v3:";
/// A session id longer than this is not compared.
pub const MAX_SESSION_CHARS: usize = 256;

/// Settings that change what the provider's prompt cache sees.
pub const CACHE_SETTINGS: [&str; 21] = [
    "system",
    "instructions",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "text",
    "reasoning",
    "reasoning_effort",
    "thinking",
    "verbosity",
    "output_config",
    "output_format",
    "speed",
    "prompt_cache_key",
    "cache_key",
    "cached_content",
    "previous_response_id",
    "conversation",
    "context_management",
    "compaction",
];

const OTHER_GENERIC: [&str; 14] = [
    "prompt_cache_options",
    "prompt_cache_retention",
    "cache_control",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "enable_prompt_caching",
    "cache_control_injection_points",
    "drop_params",
    "additional_drop_params",
];

/// The Anthropic messages parameters no other surface has.
pub const NATIVE_ONLY: [&str; 5] = [
    "container",
    "inference_geo",
    "mcp_servers",
    "safeguards",
    "service_tier",
];

fn is_baseline_parameter(key: &str) -> bool {
    CACHE_SETTINGS.contains(&key) || OTHER_GENERIC.contains(&key) || NATIVE_ONLY.contains(&key)
}

/// Running cost of the capture in the reference's units: a string costs 6 per character (12 when
/// it has non-ASCII), plus 2; an object 2 plus, per entry, its key, its value and 2; an array 2
/// plus, per item, the item and 1; a scalar 32. Every counted piece is a node, and nesting
/// deeper than 32 levels is over budget at once.
struct Budget {
    bytes: u64,
    nodes: u64,
}

impl Budget {
    fn add(&mut self, cost: u64) -> bool {
        self.nodes += 1;
        self.bytes = self.bytes.saturating_add(cost);
        self.bytes <= MAX_BYTES && self.nodes <= MAX_NODES
    }

    fn walk(&mut self, value: &Value, depth: usize) -> bool {
        if depth > MAX_DEPTH {
            return self.add(MAX_BYTES + 1);
        }
        match value {
            Value::String(text) => self.string(text, depth),
            Value::Object(map) => {
                if !self.add(2) {
                    return false;
                }
                for (key, item) in map {
                    if !(self.string(key, depth + 1) && self.walk(item, depth + 1) && self.add(2)) {
                        return false;
                    }
                }
                true
            }
            Value::Array(items) => {
                if !self.add(2) {
                    return false;
                }
                for item in items {
                    if !(self.walk(item, depth + 1) && self.add(1)) {
                        return false;
                    }
                }
                true
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => self.add(32),
        }
    }

    fn string(&mut self, text: &str, depth: usize) -> bool {
        if depth > MAX_DEPTH {
            return self.add(MAX_BYTES + 1);
        }
        let per_char = if text.is_ascii() { 6 } else { 12 };
        self.add(per_char * text.chars().count() as u64 + 2)
    }
}

/// Whether the value is within the capture budget: at most 4 MiB in the cost units, at most
/// 32,768 counted pieces, at most 32 levels deep.
pub fn within_budget(value: &Value) -> bool {
    Budget { bytes: 0, nodes: 0 }.walk(value, 0)
}

fn parameters(value: Option<&Value>, envelope: bool) -> Map<String, Value> {
    let Some(map) = value.and_then(Value::as_object) else {
        return Map::new();
    };
    map.iter()
        .filter(|(key, _)| is_baseline_parameter(key) || (envelope && key.as_str() == "messages"))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// The baseline-relevant parameters of a call (and, when `include_extra_body`, of its
/// `extra_body` envelope, whose `messages` are kept too). `None` when over budget.
pub fn capture_parameters(
    kwargs: &Map<String, Value>,
    include_extra_body: bool,
) -> Option<Map<String, Value>> {
    let mut captured = parameters(Some(&Value::Object(kwargs.clone())), false);
    if include_extra_body && kwargs.contains_key("extra_body") {
        captured.insert(
            "extra_body".to_owned(),
            Value::Object(parameters(kwargs.get("extra_body"), true)),
        );
    }
    let captured = Value::Object(captured);
    within_budget(&captured).then(|| captured.as_object().cloned().unwrap_or_default())
}

fn merged(configured: &Map<String, Value>, requested: &Map<String, Value>) -> Map<String, Value> {
    let mut out = configured.clone();
    out.extend(requested.clone());
    out
}

/// The request the baseline deployment would have received: the call's own non-baseline fields,
/// the deployment's configured parameters, then the caller's, with the two `tools` lists joined
/// (deployment first) when both are lists. `None` when the deployment's parameters are over
/// budget.
pub fn baseline_request(
    kwargs: &Map<String, Value>,
    caller: &Map<String, Value>,
    deployment: &Map<String, Value>,
    include_extra_body: bool,
) -> Option<Map<String, Value>> {
    let snapshot = capture_parameters(deployment, true)?;
    let from_extra = |map: &Map<String, Value>| {
        if include_extra_body {
            parameters(map.get("extra_body"), false)
        } else {
            Map::new()
        }
    };
    let configured = merged(
        &parameters(Some(&Value::Object(snapshot.clone())), false),
        &from_extra(&snapshot),
    );
    let requested = merged(
        &parameters(Some(&Value::Object(caller.clone())), false),
        &from_extra(caller),
    );
    let tool_list = |map: &Map<String, Value>| match map.get("tools") {
        None | Some(Value::Null) => Some(Vec::new()),
        Some(Value::Array(items)) => Some(items.clone()),
        Some(_) => None,
    };
    let joined_tools = match (tool_list(&configured), tool_list(&requested)) {
        (Some(mut own), Some(theirs)) if !(own.is_empty() && theirs.is_empty()) => {
            own.extend(theirs);
            Some(Value::Array(own))
        }
        _ => None,
    };
    let mut out: Map<String, Value> = kwargs
        .iter()
        .filter(|(key, _)| !is_baseline_parameter(key) && key.as_str() != "extra_body")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    out.extend(configured);
    out.extend(requested);
    if let Some(tools) = joined_tools {
        out.insert("tools".to_owned(), tools);
    }
    if !include_extra_body
        && let Some(extra) = caller
            .get("extra_body")
            .or_else(|| snapshot.get("extra_body"))
    {
        out.insert("extra_body".to_owned(), extra.clone());
    }
    Some(out)
}

fn canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (index, key) in keys.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                escaped(key, out);
                out.push(':');
                if let Some(item) = map.get(*key) {
                    canonical(item, out);
                }
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                canonical(item, out);
            }
            out.push(']');
        }
        Value::String(text) => escaped(text, out),
        other => out.push_str(&other.to_string()),
    }
}

/// A string as JSON with every non-ASCII character as `\uXXXX`.
fn escaped(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7f => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// SHA-256 hex of the value as compact JSON with sorted keys.
pub fn digest(value: &Value) -> String {
    let mut text = String::new();
    canonical(value, &mut text);
    hex::encode(Sha256::digest(text.as_bytes()))
}

/// The digest of a native request body: every field but `metadata` and `stream`.
pub fn native_body_digest(body: &Map<String, Value>) -> String {
    let kept: Map<String, Value> = body
        .iter()
        .filter(|(key, _)| !matches!(key.as_str(), "metadata" | "stream"))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    digest(&Value::Object(kept))
}

/// The scope of one comparison: the key, the session, the router, the baseline deployment, its
/// parameters and its prices. A session id that is empty or longer than 256 characters has none.
pub fn scope(
    key_hash: &str,
    session_id: &str,
    router_name: &str,
    baseline_deployment_id: &str,
    deployment_params: &Value,
    prices: &Value,
) -> Option<String> {
    if session_id.is_empty() || session_id.chars().count() > MAX_SESSION_CHARS {
        return None;
    }
    let identity = Value::Array(vec![
        Value::String("baseline_request_v4".to_owned()),
        Value::String(key_hash.to_owned()),
        Value::String(session_id.to_owned()),
        Value::String(router_name.to_owned()),
        Value::String(baseline_deployment_id.to_owned()),
        deployment_params.clone(),
        prices.clone(),
    ]);
    Some(format!("{SCOPE_PREFIX}{}", digest(&identity)))
}

/// The tokens counted for one comparison run at most this many at a time.
pub const COUNT_CONCURRENCY: usize = 8;
/// A token count is remembered this long, in seconds, and at most this many.
pub const COUNT_TTL_SECONDS: u64 = 3600;
pub const COUNT_CACHE_ENTRIES: usize = 4096;
/// The counting of one comparison ends within 3 seconds times this share.
pub const COUNT_TIMEOUT_MILLIS: u64 = 2250;

/// The fields of a Messages body a token count reads.
const COUNTED_FIELDS: [&str; 8] = [
    "messages",
    "system",
    "tools",
    "tool_choice",
    "thinking",
    "output_config",
    "cache_control",
    "speed",
];

/// Why a comparison is uncertain or not fully estimated.
pub mod reason {
    pub const INCOMPLETE_RESPONSE: &str = "incomplete_response";
    pub const UNSUPPORTED_PROVIDER: &str = "unsupported_provider";
    pub const UNSUPPORTED_SETTINGS: &str = "unsupported_baseline_settings";
    pub const TOKEN_COUNT_TIMEOUT: &str = "token_count_timeout";
    pub const TOKEN_COUNT_UNAVAILABLE: &str = "token_count_unavailable";
    pub const FINGERPRINT_KEY_UNAVAILABLE: &str = "cache_fingerprint_key_unavailable";
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Complete,
    Uncertain,
}

/// The usage the served call reported, in tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct ObservedUsage {
    pub input: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub output: u64,
}

impl ObservedUsage {
    /// The usage block of an Anthropic Messages response; `None` when it names no input or output
    /// count. Absent cache counts are zero, which the API reports when nothing was cached.
    pub fn of_response(response: &Value) -> Option<ObservedUsage> {
        let usage = response.get("usage")?;
        let count = |name: &str| usage.get(name).and_then(Value::as_u64);
        Some(ObservedUsage {
            input: count("input_tokens")?,
            cache_read: count("cache_read_input_tokens").unwrap_or(0),
            cache_write: count("cache_creation_input_tokens").unwrap_or(0),
            output: count("output_tokens")?,
        })
    }
}

/// What is kept about one comparison: outcome, digests and counts, never message content.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Observation {
    pub version: u8,
    pub outcome: Outcome,
    pub baseline_equivalent: bool,
    pub reason: Option<&'static str>,
    pub started_at_micros: i64,
    pub available_at_micros: i64,
    pub selected_digest: Option<String>,
    pub baseline_digest: Option<String>,
    pub usage: Option<ObservedUsage>,
    /// The input tokens the baseline request counts to.
    pub baseline_input_tokens: Option<u64>,
    /// The cache plan of the baseline request with the token count of the whole request and of
    /// every breakpoint prefix; `None` when the request has none counted.
    pub cache_plan: Option<CountedCachePlan>,
}

impl Observation {
    pub const VERSION: u8 = 3;

    /// An observation that carries no estimate, with `reason` saying why.
    pub fn uncertain(
        started_at_micros: i64,
        available_at_micros: i64,
        reason: &'static str,
    ) -> Self {
        Observation {
            version: Self::VERSION,
            outcome: Outcome::Uncertain,
            baseline_equivalent: false,
            reason: Some(reason),
            started_at_micros,
            available_at_micros,
            selected_digest: None,
            baseline_digest: None,
            usage: None,
            baseline_input_tokens: None,
            cache_plan: None,
        }
    }

    /// The stored text: compact JSON.
    pub fn data(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

/// A call is finalized only when its provider is Anthropic, it answered 200 and its response is
/// complete (a stream whose end was not seen is not).
pub fn finalizes(provider: &str, status: u16, complete: bool) -> bool {
    provider == "anthropic" && status == 200 && complete
}

/// The body a token count of `projected` is asked with: the fields a count reads, for `model`.
pub fn count_body(projected: &Map<String, Value>, model: &str) -> Map<String, Value> {
    let mut body: Map<String, Value> = COUNTED_FIELDS
        .iter()
        .filter_map(|name| {
            projected
                .get(*name)
                .map(|value| ((*name).to_owned(), value.clone()))
        })
        .collect();
    body.insert("model".to_owned(), Value::String(model.to_owned()));
    body
}

/// Token counts remembered by the digest of what was counted: each lives [`COUNT_TTL_SECONDS`]
/// and at most [`COUNT_CACHE_ENTRIES`] are kept, the oldest dropped first. The caller supplies a
/// clock in whole seconds, so the cache itself reads no time.
#[derive(Debug, Default)]
pub struct CountCache {
    entries: std::collections::HashMap<String, CountEntry>,
    next: u64,
}

#[derive(Debug, Clone, Copy)]
struct CountEntry {
    tokens: u64,
    expires_at: u64,
    sequence: u64,
}

impl CountCache {
    pub fn get(&self, key: &str, now: u64) -> Option<u64> {
        self.entries
            .get(key)
            .filter(|entry| entry.expires_at > now)
            .map(|entry| entry.tokens)
    }

    pub fn put(&mut self, key: String, tokens: u64, now: u64) {
        self.entries
            .retain(|name, entry| entry.expires_at > now && *name != key);
        while self.entries.len() >= COUNT_CACHE_ENTRIES {
            let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.sequence)
                .map(|(name, _)| name.clone())
            else {
                break;
            };
            self.entries.remove(&oldest);
        }
        self.next += 1;
        self.entries.insert(
            key,
            CountEntry {
                tokens,
                expires_at: now + COUNT_TTL_SECONDS,
                sequence: self.next,
            },
        );
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
