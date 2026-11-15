//! `logging_policy`: what request and response content may leave the gateway, per org, team
//! and key, merged strictest-wins (§8.19.8).

use serde::{Deserialize, Serialize};

pub const MAX_RETENTION_DAYS: u16 = 3650;
pub const MAX_CONTENT_BYTES: u32 = 4 * 1024 * 1024;
const DEFAULT_CONTENT_BYTES: u32 = 64 * 1024;
const DEFAULT_RETENTION_DAYS: u16 = 7;

/// The most a per-request override may relax a policy to: bodies stay redacted.
pub const REQUEST_OVERRIDE_CEILING: ContentMode = ContentMode::Redacted;

/// Request headers that carry credentials and so can never enter an event.
pub const AUTH_HEADERS: [&str; 7] = [
    "authorization",
    "proxy-authorization",
    "cookie",
    "x-api-key",
    "x-litellm-api-key",
    "api-key",
    "x-goog-api-key",
];

/// Ordered strictest first, so `min` is the stricter of two modes.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ContentMode {
    #[default]
    None,
    Redacted,
    Full,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum RedactionRule {
    Secrets,
    Pii { entities: Vec<String> },
    Cel { expr: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestOverride {
    pub content: ContentMode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoggingPolicy {
    pub content: ContentMode,
    pub redaction: Vec<RedactionRule>,
    pub max_content_bytes: u32,
    pub retention_days: u16,
    pub exclude_fields: Vec<String>,
    pub redact_identity: bool,
    pub header_allowlist: Vec<String>,
    pub allow_request_override: bool,
    pub allow_request_disable: bool,
}

impl Default for LoggingPolicy {
    fn default() -> LoggingPolicy {
        LoggingPolicy {
            content: ContentMode::None,
            redaction: vec![RedactionRule::Secrets],
            max_content_bytes: DEFAULT_CONTENT_BYTES,
            retention_days: DEFAULT_RETENTION_DAYS,
            exclude_fields: Vec::new(),
            redact_identity: false,
            header_allowlist: vec!["user-agent".to_owned(), "x-litellm-*".to_owned()],
            allow_request_override: false,
            allow_request_disable: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PolicyError {
    #[error("retention_days {0} exceeds the maximum")]
    RetentionOutOfRange(u16),
    #[error("max_content_bytes {0} exceeds the maximum")]
    ContentBytesOutOfRange(u32),
    #[error("header `{0}` carries credentials and cannot be allow-listed")]
    CredentialHeader(String),
}

fn is_auth_header(name: &str) -> bool {
    AUTH_HEADERS.iter().any(|h| h.eq_ignore_ascii_case(name))
}

/// Whether `list` admits the header `name`: entries are exact names or `prefix*`, matched
/// case-insensitively, and credential headers are refused even when a wildcard covers them.
pub fn header_permitted(list: &[String], name: &str) -> bool {
    if is_auth_header(name) {
        return false;
    }
    let name = name.to_ascii_lowercase();
    list.iter().any(|entry| entry_covers(entry, &name))
}

fn entry_covers(entry: &str, name: &str) -> bool {
    match entry.strip_suffix('*') {
        Some(prefix) => name.starts_with(&prefix.to_ascii_lowercase()),
        None => entry.eq_ignore_ascii_case(name),
    }
}

/// An entry is covered by `list` when everything the entry admits, `list` admits too.
fn covered_by(entry: &str, list: &[String]) -> bool {
    let entry = entry.to_ascii_lowercase();
    list.iter().any(|other| match other.strip_suffix('*') {
        Some(prefix) => {
            let base = entry.strip_suffix('*').unwrap_or(&entry);
            base.starts_with(&prefix.to_ascii_lowercase())
        }
        None => other.eq_ignore_ascii_case(&entry),
    })
}

fn push_unique<T: PartialEq>(out: &mut Vec<T>, item: T) {
    if !out.contains(&item) {
        out.push(item);
    }
}

fn union<T: PartialEq + Clone>(a: &[T], b: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    for item in a.iter().chain(b) {
        push_unique(&mut out, item.clone());
    }
    out
}

fn narrow_allowlist(a: &[String], b: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for entry in a.iter().filter(|e| covered_by(e, b)) {
        push_unique(&mut out, entry.clone());
    }
    for entry in b.iter().filter(|e| covered_by(e, a)) {
        push_unique(&mut out, entry.clone());
    }
    out
}

/// Child can only tighten the parent: stricter content mode, smaller limits, more excluded
/// fields, fewer allowed headers, identity redaction if either asks, request overrides only if
/// both allow, and the union of redaction rules.
pub fn merge(parent: &LoggingPolicy, child: &LoggingPolicy) -> LoggingPolicy {
    LoggingPolicy {
        content: parent.content.min(child.content),
        redaction: union(&parent.redaction, &child.redaction),
        max_content_bytes: parent.max_content_bytes.min(child.max_content_bytes),
        retention_days: parent.retention_days.min(child.retention_days),
        exclude_fields: union(&parent.exclude_fields, &child.exclude_fields),
        redact_identity: parent.redact_identity || child.redact_identity,
        header_allowlist: narrow_allowlist(&parent.header_allowlist, &child.header_allowlist),
        allow_request_override: parent.allow_request_override && child.allow_request_override,
        allow_request_disable: parent.allow_request_disable && child.allow_request_disable,
    }
}

/// The destination can only tighten; a request can relax only when the policy allows it, and
/// never past [`REQUEST_OVERRIDE_CEILING`] (unless the policy itself is already looser).
pub fn effective_content(
    policy: &LoggingPolicy,
    destination: Option<ContentMode>,
    request: Option<RequestOverride>,
) -> ContentMode {
    let relaxed = match request {
        Some(r) if policy.allow_request_override => {
            policy.content.max(r.content.min(REQUEST_OVERRIDE_CEILING))
        }
        _ => policy.content,
    };
    destination.map_or(relaxed, |d| relaxed.min(d))
}

pub fn validate(p: &LoggingPolicy) -> Result<(), PolicyError> {
    if p.retention_days > MAX_RETENTION_DAYS {
        return Err(PolicyError::RetentionOutOfRange(p.retention_days));
    }
    if p.max_content_bytes > MAX_CONTENT_BYTES {
        return Err(PolicyError::ContentBytesOutOfRange(p.max_content_bytes));
    }
    match p.header_allowlist.iter().find(|h| is_auth_header(h)) {
        Some(h) => Err(PolicyError::CredentialHeader(h.clone())),
        None => Ok(()),
    }
}
