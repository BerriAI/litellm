//! Audit trail helpers and the `audit-logs` resource (design §8.9, §8.11.8; plan P10 Task 5b,
//! D9): the redacted before/after diff a write records as `audit_log.details`, and the read use
//! cases of the trail. Rows are append-only (the database refuses UPDATE, DELETE and TRUNCATE),
//! so nothing here writes them.

use std::future::Future;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::admin::visible_scope;
use litellm_domain::authz::AdminResource;
use litellm_domain::ids::{EventId, OrgId};
pub use litellm_ports::audit::AuditRow;
use litellm_ports::audit::{AuditFilter, AuditReadRepo};
use litellm_ports::tenancy::Actor;
use litellm_util::redaction::SecretRedactor;
use serde_json::{Map, Value};

use super::failure::{AdminFailure, FieldError};
pub use super::tenancy::audit_entry;

/// What replaces the value of a secret-named field.
pub const REDACTED: &str = "[redacted]";

/// A field whose name contains one of these is a secret: its value never reaches the trail.
const SECRET_NAME_PARTS: [&str; 7] = [
    "secret",
    "password",
    "token",
    "key",
    "api_key",
    "ciphertext",
    "hash",
];

/// The longest span of one `audit-logs` list (it bounds the scan).
pub const MAX_WINDOW: SignedDuration = SignedDuration::from_hours(31 * 24);

/// Builders of `audit_log.details`.
pub struct AuditDetails;

impl AuditDetails {
    /// `{"changes": {"<path>": {"before": .., "after": ..}}}` for every leaf that differs between
    /// `before` and `after`; objects are walked, arrays and scalars compared whole. The value of
    /// a leaf whose path holds a secret name (or one of `redact`) is replaced by [`REDACTED`] on
    /// both sides, the change itself stays visible.
    pub fn diff(before: &Value, after: &Value, redact: &[&str]) -> Value {
        let mut changes = Map::new();
        walk("", before, after, redact, &mut changes);
        let mut details = Map::new();
        details.insert("changes".to_owned(), Value::Object(changes));
        Value::Object(details)
    }

    /// `details` with every string passed through the secret redactor, so a secret shape in a
    /// free-text value is removed even when its field name is harmless.
    pub fn scrub(details: &Value, redactor: &SecretRedactor) -> Value {
        match details {
            Value::String(text) => Value::String(redactor.redact(text)),
            Value::Array(items) => {
                Value::Array(items.iter().map(|v| Self::scrub(v, redactor)).collect())
            }
            Value::Object(map) => Value::Object(
                map.iter()
                    .map(|(k, v)| (k.clone(), Self::scrub(v, redactor)))
                    .collect(),
            ),
            other => other.clone(),
        }
    }
}

fn is_secret_path(path: &str, redact: &[&str]) -> bool {
    path.split('.').any(|segment| {
        let lower = segment.to_ascii_lowercase();
        SECRET_NAME_PARTS.iter().any(|part| lower.contains(part))
            || redact.iter().any(|name| lower == name.to_ascii_lowercase())
    })
}

fn walk(path: &str, before: &Value, after: &Value, redact: &[&str], out: &mut Map<String, Value>) {
    if let (Value::Object(b), Value::Object(a)) = (before, after) {
        let names: std::collections::BTreeSet<&String> = b.keys().chain(a.keys()).collect();
        for name in names {
            let child = if path.is_empty() {
                name.clone()
            } else {
                format!("{path}.{name}")
            };
            walk(
                &child,
                b.get(name).unwrap_or(&Value::Null),
                a.get(name).unwrap_or(&Value::Null),
                redact,
                out,
            );
        }
        return;
    }
    if before == after {
        return;
    }
    let shown = |value: &Value| {
        if is_secret_path(path, redact) {
            Value::String(REDACTED.to_owned())
        } else {
            value.clone()
        }
    };
    let mut change = Map::new();
    change.insert("before".to_owned(), shown(before));
    change.insert("after".to_owned(), shown(after));
    out.insert(path.to_owned(), Value::Object(change));
}

/// The filters of an `audit-logs` list as a request states them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditListQuery {
    pub org: Option<OrgId>,
    pub actor_id: Option<String>,
    pub target_kind: Option<String>,
    pub target_id: Option<String>,
    pub action: Option<String>,
    pub from: Timestamp,
    pub to: Timestamp,
}

/// What the HTTP layer needs from the audit trail.
pub trait AuditFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        query: AuditListQuery,
        after: Option<(Timestamp, EventId)>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<AuditRow>, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: EventId,
    ) -> impl Future<Output = Result<AuditRow, AdminFailure>> + Send;
}

/// The audit trail reads. `audit:read` is held by platform roles and, for their own organization,
/// by organization admins; every other role is refused.
pub struct AuditAdmin<R> {
    repo: R,
}

impl<R: AuditReadRepo> AuditAdmin<R> {
    pub fn new(repo: R) -> AuditAdmin<R> {
        AuditAdmin { repo }
    }
}

fn invalid(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

impl<R: AuditReadRepo + 'static> AuditFlows for AuditAdmin<R> {
    async fn list(
        &self,
        actor: &Actor,
        query: AuditListQuery,
        after: Option<(Timestamp, EventId)>,
        limit: u32,
    ) -> Result<Vec<AuditRow>, AdminFailure> {
        let scope = visible_scope(&actor.subject, AdminResource::AuditLogs);
        if scope == litellm_domain::admin::VisibleScope::Nothing {
            return Err(AdminFailure::Forbidden);
        }
        if query.to <= query.from {
            return Err(invalid("to", "must be after `from`"));
        }
        if query.to.duration_since(query.from) > MAX_WINDOW {
            return Err(invalid("to", "the window is at most 31 days"));
        }
        let filter = AuditFilter {
            org: query.org,
            actor_id: query.actor_id,
            target_kind: query.target_kind,
            target_id: query.target_id,
            action: query.action,
            from: query.from,
            to: query.to,
        };
        self.repo
            .list(&scope, &filter, after, limit)
            .await
            .map_err(|_| AdminFailure::Persistence)
    }

    async fn get(&self, actor: &Actor, id: EventId) -> Result<AuditRow, AdminFailure> {
        let scope = visible_scope(&actor.subject, AdminResource::AuditLogs);
        if scope == litellm_domain::admin::VisibleScope::Nothing {
            return Err(AdminFailure::Forbidden);
        }
        self.repo
            .get(&scope, id)
            .await
            .map_err(|_| AdminFailure::Persistence)?
            .ok_or(AdminFailure::NotFound)
    }
}
