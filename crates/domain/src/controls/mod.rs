//! Request-level gateway controls (§8.4.1, ADR-036, A.3.13): the `litellm` body object and the
//! `x-litellm-<name>` headers parse into one strongly typed `RequestControls`, then every set
//! field passes its static `ControlRule` against the caller and the target group.

pub mod legacy;
pub mod rules;

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::time::Duration;

use litellm_util::secret::SecretValue;
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use url::Url;

use crate::ids::DeploymentId;
use crate::router::Timeouts;

use rules::{ControlField, ControlRule, HeaderKind, rule_of};

pub const MAX_FALLBACKS: usize = 5;
pub const MAX_METADATA_BYTES: usize = 16 * 1024;
pub const MAX_SPEND_METADATA_BYTES: usize = 4 * 1024;

/// Empty lists and `None` mean "not requested". Durations are written as seconds.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RequestControls {
    pub fallbacks: Vec<String>,
    pub context_window_fallbacks: Vec<String>,
    pub content_policy_fallbacks: Vec<String>,
    pub disable_fallbacks: Option<bool>,
    pub num_retries: Option<u32>,
    #[serde(deserialize_with = "seconds")]
    pub timeout: Option<Duration>,
    #[serde(deserialize_with = "seconds")]
    pub stream_timeout: Option<Duration>,
    #[serde(deserialize_with = "seconds")]
    pub keepalive_seconds: Option<Duration>,
    pub priority: Option<String>,
    pub deployment_id: Option<DeploymentId>,
    pub fastest_response: Option<bool>,
    pub region: Option<String>,
    pub tags: Vec<String>,
    pub session_id: Option<String>,
    pub cache: CacheControls,
    pub metadata: Option<Map<String, Value>>,
    pub spend_metadata: Option<Map<String, Value>>,
    pub trace: TraceControls,
    pub end_user: Option<String>,
    pub drop_params: Option<bool>,
    pub drop: Vec<String>,
    pub upstream_headers: BTreeMap<String, String>,
    pub response: ResponseControls,
    pub mock: Option<MockControls>,
    pub fault_injection: Option<FaultInjection>,
    pub credentials: Option<RequestCredentials>,
    pub logging: LoggingControls,
    pub search_tool: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CacheControls {
    pub no_cache: Option<bool>,
    pub no_store: Option<bool>,
    #[serde(deserialize_with = "seconds")]
    pub ttl: Option<Duration>,
    #[serde(deserialize_with = "seconds")]
    pub max_age: Option<Duration>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TraceControls {
    pub name: Option<String>,
    pub user_id: Option<String>,
    pub version: Option<String>,
    pub release: Option<String>,
    pub metadata: Option<Map<String, Value>>,
    pub mask_input: Option<bool>,
    pub mask_output: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ResponseControls {
    pub merge_reasoning: Option<bool>,
    pub signature_in_tool_call_id: Option<bool>,
    pub validate_json_schema: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MockControls {
    pub response: Option<String>,
    pub tool_calls: Option<Vec<Value>>,
    pub timeout: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaultKind {
    RateLimit,
    ContextWindow,
    ContentPolicy,
    ServerError,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaultInjection {
    pub kind: FaultKind,
    pub attempts: NonZeroU32,
}

/// BYOK per request (§8.4.1.3): `api_key` is required, so an `api_base` never reaches the
/// platform credential. `Debug` redacts the key and there is no `Serialize`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestCredentials {
    pub api_key: SecretValue,
    pub api_base: Option<Url>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoggingControls {
    pub redact: Option<bool>,
}

/// What the caller and the target group allow. `group_cache_ttl` is the group's cache TTL
/// (`None` when the group does not cache); `key_regions = None` means unrestricted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlContext {
    pub capabilities: BTreeSet<rules::Capability>,
    pub group_flags: BTreeSet<rules::GroupFlag>,
    pub group_max_retries: u32,
    pub group_timeouts: Timeouts,
    pub group_cache_ttl: Option<Duration>,
    pub key_max_priority: Option<String>,
    pub key_regions: Option<BTreeSet<String>>,
    pub platform_allow_fault_injection: bool,
}

/// A control the request set and the rule it passed; `Capability` uses feed `controls_used`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsedControl {
    pub field: ControlField,
    pub rule: ControlRule,
}

/// Every variant names the offending control and never its value (values may be secrets).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ControlError {
    #[error("unknown control parameter `{name}`")]
    Unknown { name: String },
    #[error("control parameter `{name}` has different values in the header and the body")]
    Conflict { name: String },
    #[error("control parameter `{name}` may only narrow the configured value")]
    Widening { name: String },
    #[error("control parameter `{name}` requires {rule}")]
    NotPermitted { name: String, rule: ControlRule },
    #[error("control parameter `{name}` is not accepted")]
    Rejected { name: String },
    #[error("control parameter `{name}` exceeds the limit of {max}")]
    TooLarge { name: String, max: usize },
    #[error("control parameter `{name}` has an invalid value")]
    Invalid { name: String },
}

const HEADER_PREFIX: &str = "x-litellm-";

/// `x-litellm-*` headers other components own (auth, tracing, agents, MCP filters, smart
/// routing hints, callbacks); they are not request controls.
const FOREIGN_HEADERS: &[&str] = &[
    "api-key",
    "trace-id",
    "agent-id",
    "semantic-filter",
    "semantic-filter-tools",
    "min-quality-tier",
    "adaptive-router-model",
    "disable-callbacks",
];

/// Paths inside the typed objects that are not separate controls.
const NESTED_PATHS: &[&str] = &[
    "cache",
    "trace",
    "response",
    "logging",
    "mock.response",
    "mock.tool_calls",
    "mock.timeout",
    "fault_injection.kind",
    "fault_injection.attempts",
    "credentials.api_key",
    "credentials.api_base",
];

/// Controls whose keys are caller-chosen.
const FREE_FORM: &[&str] = &[
    "metadata",
    "spend_metadata",
    "trace.metadata",
    "upstream_headers",
];

/// Auth, routing and framing headers `upstream_headers` can never set (A.3.13.4).
const NEVER_FORWARDED: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
    "cookie",
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "te",
    "upgrade",
];

/// `n` changes the response shape; the output limits bound the cost (A.3.13.4).
const NOT_DROPPABLE: &[&str] = &[
    "n",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
];

/// Parses the `litellm` object (`body`, already taken out of the request) and the
/// `x-litellm-<name>` headers. A control in both places must have the same typed value.
pub fn parse_controls(
    headers: &[(String, String)],
    body: Option<&Value>,
) -> Result<RequestControls, ControlError> {
    let from_body = match body {
        None => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(_) => return Err(invalid("litellm")),
    };
    let merged = merge(from_body, header_controls(headers)?)?;
    let controls = decode(&Value::Object(merged))?;
    validate(&controls)?;
    Ok(controls)
}

/// Checks every set control against its rule; returns them in `ControlField::ALL` order.
pub fn check_controls(
    c: &RequestControls,
    ctx: &ControlContext,
) -> Result<Vec<UsedControl>, ControlError> {
    ControlField::ALL
        .into_iter()
        .filter(|f| is_set(*f, c))
        .map(|field| {
            let rule = rule_of(field);
            permit(field, rule, c, ctx)?;
            Ok(UsedControl { field, rule })
        })
        .collect()
}

fn invalid(name: &str) -> ControlError {
    ControlError::Invalid {
        name: name.to_owned(),
    }
}

fn seconds<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Duration>, D::Error> {
    Option::<f64>::deserialize(d)?
        .map(|s| Duration::try_from_secs_f64(s).map_err(serde::de::Error::custom))
        .transpose()
}

fn header_controls(headers: &[(String, String)]) -> Result<Map<String, Value>, ControlError> {
    let mut controls = Map::new();
    for (name, raw) in headers {
        let name = name.to_ascii_lowercase();
        let Some(suffix) = name.strip_prefix(HEADER_PREFIX) else {
            continue;
        };
        if FOREIGN_HEADERS.contains(&suffix) {
            continue;
        }
        let Some((field, kind)) = ControlField::from_header(suffix) else {
            return Err(ControlError::Unknown { name });
        };
        let path = field.path();
        let value = header_value(kind, raw.trim()).ok_or_else(|| invalid(path))?;
        if let Some(seen) = controls.get(path)
            && !same_value(path, seen, &value)?
        {
            return Err(ControlError::Conflict {
                name: path.to_owned(),
            });
        }
        controls.insert(path.to_owned(), value);
    }
    Ok(controls)
}

fn header_value(kind: HeaderKind, raw: &str) -> Option<Value> {
    match kind {
        HeaderKind::Bool => match raw {
            "true" => Some(Value::Bool(true)),
            "false" => Some(Value::Bool(false)),
            _ => None,
        },
        HeaderKind::Number => serde_json::from_str::<Value>(raw)
            .ok()
            .filter(Value::is_number),
        HeaderKind::Text => (!raw.is_empty()).then(|| Value::String(raw.to_owned())),
        HeaderKind::List => {
            let items: Vec<Value> = raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| Value::String(s.to_owned()))
                .collect();
            (!items.is_empty()).then_some(Value::Array(items))
        }
    }
}

fn merge(
    body: Map<String, Value>,
    headers: Map<String, Value>,
) -> Result<Map<String, Value>, ControlError> {
    let mut merged = body;
    for (path, value) in headers {
        match merged.get(&path) {
            Some(existing) if !same_value(&path, existing, &value)? => {
                return Err(ControlError::Conflict { name: path });
            }
            Some(_) => {}
            None => {
                merged.insert(path, value);
            }
        }
    }
    Ok(merged)
}

/// Header strings and JSON body values compare after typing (`"2"` equals `2.0` seconds).
fn same_value(path: &str, a: &Value, b: &Value) -> Result<bool, ControlError> {
    let typed = |v: &Value| {
        decode(&Value::Object(Map::from_iter([(
            path.to_owned(),
            v.clone(),
        )])))
    };
    Ok(typed(a)? == typed(b)?)
}

fn decode(object: &Value) -> Result<RequestControls, ControlError> {
    serde_path_to_error::deserialize(object).map_err(|e| {
        let keys: Vec<&str> = e
            .path()
            .iter()
            .filter_map(|segment| match segment {
                serde_path_to_error::Segment::Map { key } => Some(key.as_str()),
                _ => None,
            })
            .collect();
        classify(&keys.join("."))
    })
}

/// Names a decode failure: a rejected control or legacy name, a bad value of a known control,
/// or an unknown name.
fn classify(path: &str) -> ControlError {
    let name = || if path.is_empty() { "litellm" } else { path }.to_owned();
    let field = ControlField::from_path(path);
    if field.is_some_and(|f| rule_of(f) == ControlRule::Rejected) {
        return ControlError::Rejected { name: name() };
    }
    let in_free_form = FREE_FORM.iter().any(|f| {
        path.strip_prefix(f)
            .is_some_and(|rest| rest.starts_with('.'))
    });
    if path.is_empty() || field.is_some() || NESTED_PATHS.contains(&path) || in_free_form {
        return ControlError::Invalid { name: name() };
    }
    let leaf = path.rsplit('.').next().unwrap_or(path);
    if legacy::replacement_of(leaf) == Some(legacy::REJECTED) {
        return ControlError::Rejected { name: name() };
    }
    ControlError::Unknown { name: name() }
}

fn validate(c: &RequestControls) -> Result<(), ControlError> {
    let lists = [
        (ControlField::Fallbacks, &c.fallbacks),
        (
            ControlField::ContextWindowFallbacks,
            &c.context_window_fallbacks,
        ),
        (
            ControlField::ContentPolicyFallbacks,
            &c.content_policy_fallbacks,
        ),
    ];
    if let Some((field, _)) = lists.iter().find(|(_, l)| l.len() > MAX_FALLBACKS) {
        return Err(too_large(*field, MAX_FALLBACKS));
    }
    if let Some(metadata) = &c.metadata {
        if let Some(key) = metadata
            .keys()
            .find(|k| legacy::is_reserved_metadata_key(k))
        {
            return Err(rejected_entry(ControlField::Metadata, key));
        }
        if json_len(metadata) > MAX_METADATA_BYTES {
            return Err(too_large(ControlField::Metadata, MAX_METADATA_BYTES));
        }
    }
    if c.spend_metadata
        .as_ref()
        .is_some_and(|m| json_len(m) > MAX_SPEND_METADATA_BYTES)
    {
        return Err(too_large(
            ControlField::SpendMetadata,
            MAX_SPEND_METADATA_BYTES,
        ));
    }
    if let Some(header) = c.upstream_headers.keys().find(|h| never_forwarded(h)) {
        return Err(rejected_entry(ControlField::UpstreamHeaders, header));
    }
    if let Some(param) = c.drop.iter().find(|p| NOT_DROPPABLE.contains(&p.as_str())) {
        return Err(rejected_entry(ControlField::Drop, param));
    }
    Ok(())
}

fn too_large(field: ControlField, max: usize) -> ControlError {
    ControlError::TooLarge {
        name: field.path().to_owned(),
        max,
    }
}

fn rejected_entry(field: ControlField, entry: &str) -> ControlError {
    ControlError::Rejected {
        name: format!("{}.{entry}", field.path()),
    }
}

/// Compact JSON length; an unserializable map counts as over every limit (fail closed).
fn json_len(map: &Map<String, Value>) -> usize {
    serde_json::to_vec(map).map_or(usize::MAX, |bytes| bytes.len())
}

fn never_forwarded(header: &str) -> bool {
    let header = header.to_ascii_lowercase();
    header.starts_with(HEADER_PREFIX) || NEVER_FORWARDED.contains(&header.as_str())
}

fn is_set(field: ControlField, c: &RequestControls) -> bool {
    match field {
        ControlField::Fallbacks => !c.fallbacks.is_empty(),
        ControlField::ContextWindowFallbacks => !c.context_window_fallbacks.is_empty(),
        ControlField::ContentPolicyFallbacks => !c.content_policy_fallbacks.is_empty(),
        ControlField::DisableFallbacks => c.disable_fallbacks.is_some(),
        ControlField::NumRetries => c.num_retries.is_some(),
        ControlField::Timeout => c.timeout.is_some(),
        ControlField::StreamTimeout => c.stream_timeout.is_some(),
        ControlField::KeepaliveSeconds => c.keepalive_seconds.is_some(),
        ControlField::Priority => c.priority.is_some(),
        ControlField::DeploymentId => c.deployment_id.is_some(),
        ControlField::FastestResponse => c.fastest_response.is_some(),
        ControlField::Region => c.region.is_some(),
        ControlField::Tags => !c.tags.is_empty(),
        ControlField::SessionId => c.session_id.is_some(),
        ControlField::CacheNoCache => c.cache.no_cache.is_some(),
        ControlField::CacheNoStore => c.cache.no_store.is_some(),
        ControlField::CacheTtl => c.cache.ttl.is_some(),
        ControlField::CacheMaxAge => c.cache.max_age.is_some(),
        ControlField::CacheNamespace => false,
        ControlField::Metadata => c.metadata.is_some(),
        ControlField::SpendMetadata => c.spend_metadata.is_some(),
        ControlField::TraceName => c.trace.name.is_some(),
        ControlField::TraceUserId => c.trace.user_id.is_some(),
        ControlField::TraceVersion => c.trace.version.is_some(),
        ControlField::TraceRelease => c.trace.release.is_some(),
        ControlField::TraceMetadata => c.trace.metadata.is_some(),
        ControlField::TraceMaskInput => c.trace.mask_input.is_some(),
        ControlField::TraceMaskOutput => c.trace.mask_output.is_some(),
        ControlField::EndUser => c.end_user.is_some(),
        ControlField::DropParams => c.drop_params.is_some(),
        ControlField::Drop => !c.drop.is_empty(),
        ControlField::UpstreamHeaders => !c.upstream_headers.is_empty(),
        ControlField::ResponseMergeReasoning => c.response.merge_reasoning.is_some(),
        ControlField::ResponseSignatureInToolCallId => {
            c.response.signature_in_tool_call_id.is_some()
        }
        ControlField::ResponseValidateJsonSchema => c.response.validate_json_schema.is_some(),
        ControlField::Mock => c.mock.is_some(),
        ControlField::FaultInjection => c.fault_injection.is_some(),
        ControlField::Credentials => c.credentials.is_some(),
        ControlField::LoggingRedact => c.logging.redact == Some(true),
        ControlField::LoggingRedactOptOut => c.logging.redact == Some(false),
        ControlField::SearchTool => c.search_tool.is_some(),
    }
}

fn permit(
    field: ControlField,
    rule: ControlRule,
    c: &RequestControls,
    ctx: &ControlContext,
) -> Result<(), ControlError> {
    let name = field.path().to_owned();
    let allowed = match rule {
        ControlRule::Open => true,
        ControlRule::Narrow if widens(field, c, ctx) => {
            return Err(ControlError::Widening { name });
        }
        ControlRule::Narrow => true,
        ControlRule::Capability(_)
            if field == ControlField::FaultInjection && !ctx.platform_allow_fault_injection =>
        {
            return Err(ControlError::Rejected { name });
        }
        ControlRule::Capability(cap) => ctx.capabilities.contains(&cap),
        ControlRule::GroupOpt(flag) => ctx.group_flags.contains(&flag),
        ControlRule::Rejected => return Err(ControlError::Rejected { name }),
    };
    if allowed {
        Ok(())
    } else {
        Err(ControlError::NotPermitted { name, rule })
    }
}

/// Whether a `Narrow` control loosens what the group or key configures. Without a key maximum a
/// priority cannot be verified as a downgrade; the class order itself is `effective_class` (D9).
fn widens(field: ControlField, c: &RequestControls, ctx: &ControlContext) -> bool {
    let t = &ctx.group_timeouts;
    match field {
        ControlField::NumRetries => c.num_retries.is_some_and(|n| n > ctx.group_max_retries),
        ControlField::Timeout => c.timeout.is_some_and(|d| d > t.total_non_stream),
        ControlField::StreamTimeout => c.stream_timeout.is_some_and(|d| d > t.ttft || d > t.idle),
        ControlField::Priority => c.priority.is_some() && ctx.key_max_priority.is_none(),
        ControlField::FastestResponse => c.fastest_response == Some(true),
        ControlField::Region => match (&c.region, &ctx.key_regions) {
            (Some(region), Some(allowed)) => !allowed.contains(region),
            _ => false,
        },
        ControlField::CacheTtl => match (c.cache.ttl, ctx.group_cache_ttl) {
            (Some(ttl), Some(max)) => ttl > max,
            _ => false,
        },
        ControlField::TraceMaskInput => c.trace.mask_input == Some(false),
        ControlField::TraceMaskOutput => c.trace.mask_output == Some(false),
        _ => false,
    }
}
