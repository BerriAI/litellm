//! Request-level gateway controls (§8.4.1, ADR-036, A.3.13): the `litellm` body object and the
//! `x-litellm-<name>` headers parse into one strongly typed `RequestControls`, then every set
//! field passes its static `ControlRule` against the caller and the target group.

pub mod legacy;
pub mod rules;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::num::NonZeroU32;
use std::time::Duration;

use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use url::Url;

use crate::admission::priority::effective_class;
use crate::guardrails::mounts::RequestGuardrails;
use crate::ids::{DeploymentId, IntegrationId};
use crate::router::Timeouts;

use rules::{ControlField, ControlRule, HeaderKind, rule_of};

/// The shortest keepalive interval a client may ask for; a shorter one would make the stream
/// write keepalive lines in a tight loop.
pub const MIN_KEEPALIVE: Duration = Duration::from_secs(1);
pub const MAX_FALLBACKS: usize = 5;
pub const MAX_METADATA_BYTES: usize = 16 * 1024;
pub const MAX_SPEND_METADATA_BYTES: usize = 4 * 1024;
pub const MAX_TRACE_METADATA_BYTES: usize = 4 * 1024;
pub const MAX_TAGS: usize = 32;
/// Byte cap of one tag, `end_user` and `session_id`; they become scope and affinity keys.
pub const MAX_ID_BYTES: usize = 256;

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
    #[serde(deserialize_with = "keepalive")]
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
    pub disable_integrations: DisabledIntegrations,
    /// `true` asks for the names of the guardrails that ran and their verdicts in the response
    /// (A.3.13.5); never what a guardrail found.
    pub include_guardrail_response: Option<bool>,
    #[serde(skip)]
    pub headers: HeaderControls,
    #[serde(skip)]
    pub guardrails: RequestGuardrails,
}

/// The destinations a request asks to be left out of (§8.19.5): `no-log` stands for every optional
/// destination, every other entry is the id of an integration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DisabledIntegrations {
    pub no_log: bool,
    pub ids: BTreeSet<IntegrationId>,
}

impl DisabledIntegrations {
    pub const NO_LOG: &'static str = "no-log";

    pub fn is_empty(&self) -> bool {
        !self.no_log && self.ids.is_empty()
    }
}

impl<'de> Deserialize<'de> for DisabledIntegrations {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let entries = Vec::<String>::deserialize(d)?;
        let mut parsed = DisabledIntegrations::default();
        for entry in entries {
            if entry == DisabledIntegrations::NO_LOG {
                parsed.no_log = true;
                continue;
            }
            let id = entry
                .parse::<IntegrationId>()
                .map_err(|_| serde::de::Error::custom("not an integration id"))?;
            parsed.ids.insert(id);
        }
        Ok(parsed)
    }
}

/// Controls that exist only as `x-litellm-*` headers (A.3.13.1).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HeaderControls {
    pub min_quality_tier: Option<String>,
    pub adaptive_router_model: Option<String>,
    pub agent_id: Option<String>,
    pub semantic_filter: Option<String>,
    pub semantic_filter_tools: Vec<String>,
}

impl HeaderControls {
    /// Whether `x-litellm-semantic-filter` asks to switch the filter off, which widens the tool
    /// set the request sends and so needs a capability.
    pub fn semantic_filter_off(&self) -> bool {
        self.semantic_filter
            .as_deref()
            .is_some_and(|value| value.eq_ignore_ascii_case("off"))
    }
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
/// platform credential. `Debug` redacts the key, prints `api_base` without userinfo, query or
/// fragment, and there is no `Serialize`.
#[derive(Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestCredentials {
    pub api_key: SecretValue,
    pub api_base: Option<Url>,
}

impl fmt::Debug for RequestCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let base = self
            .api_base
            .as_ref()
            .map(|u| format!("{}{}", u.origin().ascii_serialization(), u.path()));
        f.debug_struct("RequestCredentials")
            .field("api_key", &self.api_key)
            .field("api_base", &base)
            .finish()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoggingControls {
    pub redact: Option<bool>,
}

/// What the caller and the target group allow. `group_cache_ttl` is the group's cache TTL
/// (`None` when the group does not cache); `key_regions = None` means unrestricted, and so does
/// `key_cache_controls = None` (the key's `allowed_cache_controls`, by `cache_control_name`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlContext {
    pub capabilities: BTreeSet<rules::Capability>,
    pub group_flags: BTreeSet<rules::GroupFlag>,
    pub group_max_retries: u32,
    pub group_timeouts: Timeouts,
    pub group_cache_ttl: Option<Duration>,
    pub priority: PriorityInputs,
    pub key_regions: Option<BTreeSet<String>>,
    pub key_cache_controls: Option<BTreeSet<String>>,
    pub platform_allow_fault_injection: bool,
}

/// The inputs of `admission::priority::effective_class` for this principal and group; `shares`
/// are the group's normalized shares. A requested class is accepted iff it is what that
/// function applies (D9).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PriorityInputs {
    pub team: Option<String>,
    pub key: Option<String>,
    pub key_allowed: BTreeSet<String>,
    pub shares: BTreeMap<String, Decimal>,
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
    /// `replacement` is the successor of a legacy name (A.3.13).
    #[error("unknown control parameter `{name}`{}", hint(.replacement))]
    Unknown {
        name: String,
        replacement: Option<&'static str>,
    },
    #[error("control parameter `{name}` has different values in the header and the body")]
    Conflict { name: String },
    #[error("control parameter `{name}` may only narrow the configured value")]
    Widening { name: String },
    #[error("control parameter `{name}` requires {rule}")]
    NotPermitted { name: String, rule: ControlRule },
    #[error("control parameter `{name}` is not accepted")]
    Rejected { name: String },
    #[error("control parameter `{name}` is not allowed for this key")]
    CacheControlForbidden { name: String },
    #[error("control parameter `{name}` exceeds the limit of {max}")]
    TooLarge { name: String, max: usize },
    #[error("control parameter `{name}` has an invalid value")]
    Invalid { name: String },
}

const HEADER_PREFIX: &str = "x-litellm-";

/// `x-litellm-*` headers other components own (authentication, span attributes); they are not
/// request controls.
const FOREIGN_HEADERS: &[&str] = &["api-key", "trace-id"];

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

/// Auth, signing, identity, billing, forwarding and framing headers no request and no admin
/// `forward_headers` allowlist can forward upstream (A.3.13.3/4, E-T8-1).
const NEVER_FORWARDED: &[&str] = &[
    "authorization",
    "x-api-key",
    "api-key",
    "anthropic-api-key",
    "ocp-apim-subscription-key",
    "cookie",
    "cookie2",
    "host",
    "content-length",
    "content-type",
    "content-encoding",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "te",
    "trailer",
    "upgrade",
    "expect",
    "forwarded",
    "via",
    "x-real-ip",
    "openai-organization",
    "openai-project",
];

const NEVER_FORWARDED_PREFIXES: &[&str] = &[
    "proxy-",
    "x-forwarded-",
    "x-goog-",
    "x-amz-",
    "x-ms-",
    HEADER_PREFIX,
];

/// The floor under every upstream header allowlist; case-insensitive.
pub fn is_never_forwarded(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    NEVER_FORWARDED.contains(&name.as_str())
        || NEVER_FORWARDED_PREFIXES.iter().any(|p| name.starts_with(p))
}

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
    let (from_headers, header_only) = header_controls(headers)?;
    let merged = merge(from_body, from_headers)?;
    let mut controls = RequestControls {
        headers: header_only_controls(&header_only),
        ..decode(&Value::Object(merged))?
    };
    controls.cache.max_age =
        merge_max_age(controls.cache.max_age, cache_control_max_age(headers)?)?;
    controls.logging.redact =
        merge_redact(controls.logging.redact, disable_message_redaction(headers)?)?;
    validate(&controls)?;
    Ok(controls)
}

/// The header that asks for message redaction to be switched off (A.3.13.8): it has no
/// `x-litellm-` prefix, and what it asks for is `litellm.logging.redact = false`, so the opt-out
/// capability and the team's data policy judge it like the body form. `true` asks; `false` asks
/// for nothing; any other value is invalid.
const DISABLE_MESSAGE_REDACTION_HEADER: &str = "litellm-disable-message-redaction";

fn disable_message_redaction(headers: &[(String, String)]) -> Result<Option<bool>, ControlError> {
    let mut asked = false;
    for (_, value) in headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case(DISABLE_MESSAGE_REDACTION_HEADER))
    {
        match value.trim().to_ascii_lowercase().as_str() {
            "true" => asked = true,
            "false" => {}
            _ => return Err(invalid(DISABLE_MESSAGE_REDACTION_HEADER)),
        }
    }
    Ok(asked.then_some(false))
}

/// The header may only repeat the body's opt-out; a body that asks for redaction and a header
/// that asks to switch it off conflict.
fn merge_redact(body: Option<bool>, header: Option<bool>) -> Result<Option<bool>, ControlError> {
    match (body, header) {
        (Some(true), Some(false)) => Err(ControlError::Conflict {
            name: ControlField::LoggingRedact.path().to_owned(),
        }),
        (body, header) => Ok(body.or(header)),
    }
}

/// The `s-maxage` seconds of the standard `Cache-Control` request header (A.3.13.2): the same
/// control as `litellm.cache.max_age`. Other directives are not gateway controls.
fn cache_control_max_age(headers: &[(String, String)]) -> Result<Option<Duration>, ControlError> {
    let name = ControlField::CacheMaxAge.path();
    let mut found: Option<Duration> = None;
    let directives = headers
        .iter()
        .filter(|(header, _)| header.eq_ignore_ascii_case("cache-control"))
        .flat_map(|(_, value)| value.split(','));
    for directive in directives {
        let Some((key, value)) = directive.split_once('=') else {
            continue;
        };
        if !key.trim().eq_ignore_ascii_case("s-maxage") {
            continue;
        }
        let seconds = value
            .trim()
            .trim_matches('"')
            .parse::<u64>()
            .map_err(|_| invalid(name))?;
        let seconds = Duration::from_secs(seconds);
        if found.is_some_and(|seen| seen != seconds) {
            return Err(ControlError::Conflict {
                name: name.to_owned(),
            });
        }
        found = Some(seconds);
    }
    Ok(found)
}

/// A value in both the body and the header must be the same one.
fn merge_max_age(
    body: Option<Duration>,
    header: Option<Duration>,
) -> Result<Option<Duration>, ControlError> {
    match (body, header) {
        (Some(a), Some(b)) if a != b => Err(ControlError::Conflict {
            name: ControlField::CacheMaxAge.path().to_owned(),
        }),
        (body, header) => Ok(body.or(header)),
    }
}

/// Refuses a legacy control name at the root of a request body (§8.4.1.2 item 2, A.3.13): the
/// gateway no longer reads these fields, and a refusal names the successor (`Unknown`) or says
/// the name has none (`Rejected`) instead of letting the field travel to the provider. Wire
/// parameters are not in the migration table and pass.
pub fn check_root_fields(body: &Map<String, Value>) -> Result<(), ControlError> {
    body.keys()
        .try_for_each(|name| match legacy::replacement_of(name) {
            None => Ok(()),
            Some(legacy::REJECTED) => Err(ControlError::Rejected { name: name.clone() }),
            Some(successor) => Err(ControlError::Unknown {
                name: name.clone(),
                replacement: Some(successor),
            }),
        })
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
            key_allows(field, ctx)?;
            permit(field, rule, c, ctx)?;
            Ok(UsedControl { field, rule })
        })
        .collect()
}

/// The legacy top-level `caching` body field (A.3.13.2): `false` stands for `cache.no_cache` plus
/// `cache.no_store`; `true` is refused, because whether a group caches is the administrator's
/// decision (§8.5). `controls` is the result of [`parse_controls`], so the two controls it stands
/// for are judged like any other, including by a key's `allowed_cache_controls`.
pub fn apply_caching_flag(
    controls: &mut RequestControls,
    caching: Option<&Value>,
) -> Result<(), ControlError> {
    let name = "caching";
    match caching {
        None => Ok(()),
        Some(Value::Bool(false)) => {
            for (field, current) in [
                (ControlField::CacheNoCache, &mut controls.cache.no_cache),
                (ControlField::CacheNoStore, &mut controls.cache.no_store),
            ] {
                if *current == Some(false) {
                    return Err(ControlError::Conflict {
                        name: field.path().to_owned(),
                    });
                }
                *current = Some(true);
            }
            Ok(())
        }
        Some(Value::Bool(true)) => Err(ControlError::Rejected {
            name: name.to_owned(),
        }),
        Some(_) => Err(invalid(name)),
    }
}

/// A cache control the key's `allowed_cache_controls` does not list is refused (A.3.3
/// `cache_control_check`); a key with no list allows every cache control.
fn key_allows(field: ControlField, ctx: &ControlContext) -> Result<(), ControlError> {
    match (field.cache_control_name(), &ctx.key_cache_controls) {
        (Some(control), Some(allowed)) if !allowed.contains(control) => {
            Err(ControlError::CacheControlForbidden {
                name: field.path().to_owned(),
            })
        }
        _ => Ok(()),
    }
}

/// Whether `name` is a cache control a key's `allowed_cache_controls` may list.
pub fn is_cache_control_name(name: &str) -> bool {
    ControlField::ALL
        .into_iter()
        .any(|field| field.cache_control_name() == Some(name))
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

fn keepalive<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Duration>, D::Error> {
    seconds(d)?
        .map(|every| {
            if every < MIN_KEEPALIVE {
                Err(serde::de::Error::custom(
                    "keepalive_seconds is below the floor",
                ))
            } else {
                Ok(every)
            }
        })
        .transpose()
}

fn hint(replacement: &Option<&'static str>) -> String {
    replacement.map_or_else(String::new, |r| format!(", use `{r}` instead"))
}

/// Header control values by path: those the body may also set, and the header-only ones.
type SharedAndHeaderOnly = (Map<String, Value>, Map<String, Value>);

fn header_controls(headers: &[(String, String)]) -> Result<SharedAndHeaderOnly, ControlError> {
    let mut shared = Map::new();
    let mut header_only = Map::new();
    for (name, raw) in headers {
        let name = name.to_ascii_lowercase();
        let Some(suffix) = name.strip_prefix(HEADER_PREFIX) else {
            continue;
        };
        if FOREIGN_HEADERS.contains(&suffix) {
            continue;
        }
        let Some((field, kind)) = ControlField::from_header(suffix) else {
            let replacement = legacy::header_replacement_of(&name);
            return Err(ControlError::Unknown { name, replacement });
        };
        let path = field.path();
        let value = header_value(kind, raw.trim()).ok_or_else(|| invalid(path))?;
        let target = if field.header_only() {
            &mut header_only
        } else {
            &mut shared
        };
        let conflicts = match target.get(path) {
            Some(seen) if field.header_only() => seen != &value,
            Some(seen) => !same_value(path, seen, &value)?,
            None => false,
        };
        if conflicts {
            return Err(ControlError::Conflict {
                name: path.to_owned(),
            });
        }
        target.insert(path.to_owned(), value);
    }
    Ok((shared, header_only))
}

fn header_only_controls(values: &Map<String, Value>) -> HeaderControls {
    let text = |f: ControlField| {
        values
            .get(f.path())
            .and_then(Value::as_str)
            .map(str::to_owned)
    };
    let list = |f: ControlField| {
        values
            .get(f.path())
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    };
    HeaderControls {
        min_quality_tier: text(ControlField::MinQualityTier),
        adaptive_router_model: text(ControlField::AdaptiveRouterModel),
        agent_id: text(ControlField::AgentId),
        semantic_filter: text(ControlField::SemanticFilter),
        semantic_filter_tools: list(ControlField::SemanticFilterTools),
    }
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
    let successor = legacy::replacement_of(leaf);
    if successor == Some(legacy::REJECTED) {
        return ControlError::Rejected { name: name() };
    }
    ControlError::Unknown {
        name: name(),
        replacement: successor.filter(|_| !path.contains('.')),
    }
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
    if let Some(param) = c.drop.iter().find(|p| NOT_DROPPABLE.contains(&p.as_str())) {
        return Err(rejected_entry(ControlField::Drop, param));
    }
    validate_ids(c)?;
    validate_upstream_headers(&c.upstream_headers)?;
    c.credentials
        .as_ref()
        .and_then(|cr| cr.api_base.as_ref())
        .map_or(Ok(()), validate_api_base)
}

fn validate_ids(c: &RequestControls) -> Result<(), ControlError> {
    if c.trace
        .metadata
        .as_ref()
        .is_some_and(|m| json_len(m) > MAX_TRACE_METADATA_BYTES)
    {
        return Err(too_large(
            ControlField::TraceMetadata,
            MAX_TRACE_METADATA_BYTES,
        ));
    }
    if c.tags.len() > MAX_TAGS {
        return Err(too_large(ControlField::Tags, MAX_TAGS));
    }
    let ids = c
        .tags
        .iter()
        .map(|t| (ControlField::Tags, t))
        .chain(c.end_user.iter().map(|e| (ControlField::EndUser, e)))
        .chain(c.session_id.iter().map(|s| (ControlField::SessionId, s)));
    for (field, id) in ids {
        if id.len() > MAX_ID_BYTES {
            return Err(too_large(field, MAX_ID_BYTES));
        }
    }
    Ok(())
}

/// RFC 9110 `token`.
pub(crate) fn is_token(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

fn validate_upstream_headers(headers: &BTreeMap<String, String>) -> Result<(), ControlError> {
    let path = ControlField::UpstreamHeaders.path();
    for (name, value) in headers {
        if !is_token(name) {
            return Err(invalid(path));
        }
        if value.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0)) {
            return Err(invalid(&format!("{path}.{name}")));
        }
        if is_never_forwarded(name) {
            return Err(rejected_entry(ControlField::UpstreamHeaders, name));
        }
    }
    Ok(())
}

/// The phase-1 format check of a BYOK base (§8.4.1.4); origin allowlists and address
/// policy apply at connect time (`UrlPolicy`).
fn validate_api_base(url: &Url) -> Result<(), ControlError> {
    let well_formed = matches!(url.scheme(), "http" | "https")
        && url.host_str().is_some_and(|h| !h.is_empty())
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none();
    if well_formed {
        Ok(())
    } else {
        Err(invalid("credentials.api_base"))
    }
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
        ControlField::DisableIntegrations => !c.disable_integrations.is_empty(),
        ControlField::IncludeGuardrailResponse => c.include_guardrail_response.is_some(),
        ControlField::MinQualityTier => c.headers.min_quality_tier.is_some(),
        ControlField::AdaptiveRouterModel => c.headers.adaptive_router_model.is_some(),
        ControlField::AgentId => c.headers.agent_id.is_some(),
        ControlField::SemanticFilter => c.headers.semantic_filter.is_some(),
        ControlField::SemanticFilterTools => !c.headers.semantic_filter_tools.is_empty(),
        ControlField::SemanticFilterOptOut => c.headers.semantic_filter_off(),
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

/// Whether a `Narrow` control loosens what the group or key configures. A priority widens
/// unless `effective_class` would apply exactly that class (D9: downgrades only).
fn widens(field: ControlField, c: &RequestControls, ctx: &ControlContext) -> bool {
    let t = &ctx.group_timeouts;
    let p = &ctx.priority;
    match field {
        ControlField::NumRetries => c.num_retries.is_some_and(|n| n > ctx.group_max_retries),
        ControlField::Timeout => c.timeout.is_some_and(|d| d > t.total_non_stream),
        ControlField::StreamTimeout => c.stream_timeout.is_some_and(|d| d > t.ttft || d > t.idle),
        ControlField::Priority => c.priority.as_deref().is_some_and(|requested| {
            let applied = effective_class(
                p.team.as_deref(),
                p.key.as_deref(),
                Some(requested),
                &p.key_allowed,
                &p.shares,
            );
            applied.as_deref() != Some(requested)
        }),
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
