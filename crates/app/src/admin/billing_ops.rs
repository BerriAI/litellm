//! Billing operations and manual resolution (design §8.7.1, §8.11.8; plan P10 Task 26). Reviewing
//! the ledger and resolving an uncertain operation are platform-level acts: `billing:read` and
//! `billing:resolve` belong to platform_admin and billing_admin only (an organization admin is
//! refused, whatever the operation's organization). A resolution is idempotent per key, its
//! evidence is redacted before it is stored or audited, and it is audited as `billing.resolve`.

use std::sync::Arc;

use crate::billing::{ManualResolution, WorkerCheck};
use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Decision, Subject, Target, authorize};
use litellm_domain::ids::{EventId, OperationId, OrgId};
use litellm_domain::money::Money;
use litellm_ports::billing::{BillingError, BillingRepo};
use litellm_ports::billing_ops::{
    AuditedResolver, BillingOpsRepo, OperationFilter, ResolveOutcome, ResolveRecord,
};
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdemState, IdempotencyKey, IdempotencyRepo, principal_id};
use litellm_ports::tenancy::Actor;
use litellm_util::redaction::{REDACTED, SecretRedactor};
use rust_decimal::Decimal;
use serde_json::{Value, json};

pub use litellm_ports::billing_ops::{CaptureCheck, OperationView};

use super::failure::{AdminFailure, FieldError};
use super::idempotent::request_digest;
use super::scope::failure;
use super::spend::{MAX_SPAN_DAYS, window};
use super::tenancy::audit_entry;

/// The longest window of one list.
pub const MAX_LIST_DAYS: i32 = 31;
const DEFAULT_LIMIT: usize = 50;
const MAX_LIMIT: usize = 200;
/// The most serialized bytes of the evidence a resolution may carry.
pub const EVIDENCE_MAX_BYTES: usize = 16 * 1024;
const STATES: [&str; 6] = [
    "reserved",
    "dispatched",
    "async_pending",
    "uncertain",
    "settled",
    "cancelled",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListRequest {
    pub state: Option<String>,
    pub org_id: Option<String>,
    pub request_id: Option<String>,
    pub from: Option<String>,
    pub to: Option<String>,
    pub cursor: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OperationPage {
    pub items: Vec<OperationView>,
    pub next_cursor: Option<String>,
}

/// `POST /billing-operations/{id}/resolve`: exactly one of `verified_amount` and `not_executed`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolveRequest {
    pub verified_amount: Option<String>,
    pub not_executed: bool,
    pub evidence: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    pub body: Value,
    /// The request was a retry: nothing was settled again.
    pub replayed: bool,
}

fn invalid(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

/// `value` with every string scrubbed of secret shapes and every value under a sensitive key
/// replaced; a redaction engine failure replaces the value (fail closed).
pub fn redact_json(redactor: &SecretRedactor, key: Option<&str>, value: &Value) -> Value {
    let sensitive = key.is_some_and(
        |k| !matches!(redactor.try_redact_structured(Some(k), "x"), Ok(text) if text == "x"),
    );
    if sensitive {
        return Value::String(REDACTED.to_owned());
    }
    match value {
        Value::String(text) => Value::String(
            redactor
                .try_redact(text)
                .unwrap_or_else(|_| REDACTED.to_owned()),
        ),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|v| redact_json(redactor, key, v))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), redact_json(redactor, Some(k), v)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn billing_failure(error: BillingError) -> AdminFailure {
    match error {
        BillingError::NotFound(_) => AdminFailure::NotFound,
        BillingError::Forbidden => AdminFailure::Forbidden,
        BillingError::InvalidTransition { .. } => AdminFailure::StateConflict {
            reason: "the operation is not uncertain",
        },
        BillingError::StaleGeneration { .. } | BillingError::LeaseLost => {
            AdminFailure::StateConflict {
                reason: "the operation changed while it was being resolved",
            }
        }
        other => {
            tracing::error!(error = %other, "a billing resolution failed");
            AdminFailure::Persistence
        }
    }
}

pub struct BillingOpsAdmin<O, B: BillingRepo, I, G> {
    reads: O,
    resolution: ManualResolution<B>,
    idem: I,
    ids: G,
    redactor: SecretRedactor,
    worker: Arc<dyn WorkerCheck>,
}

impl<O, B, I, G> BillingOpsAdmin<O, B, I, G>
where
    O: BillingOpsRepo,
    B: BillingRepo + AuditedResolver,
    I: IdempotencyRepo,
    G: IdGen,
{
    pub fn new(
        reads: O,
        resolution: ManualResolution<B>,
        idem: I,
        ids: G,
        redactor: SecretRedactor,
        worker: Arc<dyn WorkerCheck>,
    ) -> Self {
        BillingOpsAdmin {
            reads,
            resolution,
            idem,
            ids,
            redactor,
            worker,
        }
    }

    /// Reading and resolving are platform-level: the grant is checked at no organization, so
    /// only a platform-wide role passes.
    fn require(subject: &Subject, action: &Action) -> Result<(), AdminFailure> {
        match authorize(subject, action, &Target::default()) {
            Decision::Allow => Ok(()),
            Decision::Deny(_) => Err(AdminFailure::Forbidden),
        }
    }

    pub async fn list(
        &self,
        actor: &Actor,
        req: ListRequest,
    ) -> Result<OperationPage, AdminFailure> {
        Self::require(
            &actor.subject,
            &Action::Read(AdminResource::BillingOperations),
        )?;
        let (from, to) = window(req.from.as_deref(), req.to.as_deref(), MAX_LIST_DAYS)?;
        if let Some(state) = &req.state
            && !STATES.contains(&state.as_str())
        {
            return Err(invalid("state", "is not an operation state"));
        }
        let org = req
            .org_id
            .as_deref()
            .map(|id| {
                id.parse::<OrgId>()
                    .map_err(|_| invalid("org_id", "is not an organization id"))
            })
            .transpose()?;
        let request_id = req
            .request_id
            .as_deref()
            .map(|id| {
                id.parse::<litellm_domain::ids::RequestId>()
                    .map(|_| id.to_owned())
                    .map_err(|_| invalid("request_id", "is not a request id"))
            })
            .transpose()?;
        let after = req
            .cursor
            .as_deref()
            .map(|c| {
                c.parse::<OperationId>().map(|_| c.to_owned()).map_err(|_| {
                    AdminFailure::InvalidRequest {
                        reason: "`cursor` is not valid".to_owned(),
                    }
                })
            })
            .transpose()?;
        let limit = req.limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT);
        let filter = OperationFilter {
            state: req.state,
            org,
            request_id,
            from: from.to_string(),
            to: to.to_string(),
            after,
            limit: u32::try_from(limit + 1).unwrap_or(u32::MAX),
        };
        let mut items = self.reads.list(&filter).await.map_err(failure)?;
        let more = items.len() > limit;
        items.truncate(limit);
        let next_cursor = match (more, items.last()) {
            (true, Some(last)) => Some(last.id.to_string()),
            _ => None,
        };
        Ok(OperationPage { items, next_cursor })
    }

    pub async fn get(&self, actor: &Actor, id: &str) -> Result<OperationView, AdminFailure> {
        Self::require(
            &actor.subject,
            &Action::Read(AdminResource::BillingOperations),
        )?;
        let id: OperationId = id.parse().map_err(|_| AdminFailure::NotFound)?;
        self.reads
            .get(id)
            .await
            .map_err(failure)?
            .ok_or(AdminFailure::NotFound)
    }

    /// The capture checks of `[from, to)`; platform-wide data, so only a platform-wide read.
    pub async fn capture_rate(
        &self,
        actor: &Actor,
        from: Option<&str>,
        to: Option<&str>,
    ) -> Result<Vec<CaptureCheck>, AdminFailure> {
        if visible_scope(&actor.subject, AdminResource::Spend) != VisibleScope::Platform {
            return Err(AdminFailure::Forbidden);
        }
        let (from, to) = window(from, to, MAX_SPAN_DAYS)?;
        self.reads
            .capture_checks(&from.to_string(), &to.to_string())
            .await
            .map_err(failure)
    }

    /// Resolves an uncertain operation; a retry with the same key answers the first answer and
    /// settles nothing.
    pub async fn resolve(
        &self,
        actor: &Actor,
        id: &str,
        req: ResolveRequest,
        idem_key: &str,
        raw: &Value,
    ) -> Result<Resolved, AdminFailure> {
        Self::require(&actor.subject, &Action::ResolveBilling)?;
        let op: OperationId = id.parse().map_err(|_| AdminFailure::NotFound)?;
        let verified = self.verified(&req)?;
        let view = self
            .reads
            .get(op)
            .await
            .map_err(failure)?
            .ok_or(AdminFailure::NotFound)?;
        let evidence = redact_json(&self.redactor, None, &req.evidence);
        let slot = IdempotencyKey {
            principal_id: principal_id(actor),
            key: idem_key.to_owned(),
            request_sha256: request_digest("billing-resolve", Some(id), raw),
        };
        // A retry of a finished request answers before anything is taken over: the operation is
        // already settled, so a take-over would refuse it.
        match self.idem.lookup(&slot).await.map_err(|error| {
            tracing::error!(%error, "the idempotency lookup of a resolution failed");
            AdminFailure::Persistence
        })? {
            IdemState::Mismatch => return Err(AdminFailure::IdempotencyMismatch),
            IdemState::InFlightOrCompleted {
                response: Some(response),
                ..
            } => {
                if let Some(body) = response.get("body").filter(|b| !b.is_null()) {
                    return Ok(Resolved {
                        body: body.clone(),
                        replayed: true,
                    });
                }
                return Err(AdminFailure::IdempotencyInProgress);
            }
            IdemState::InFlightOrCompleted { response: None, .. } | IdemState::New => {}
        }
        self.require_worker_gone(op, &view.state).await?;
        let (user, lease) = self
            .resolution
            .prepare(&actor.subject, op)
            .await
            .map_err(billing_failure)?;
        let decision = if verified.is_some() {
            "settled"
        } else {
            "not_executed"
        };
        let details = json!({
            "decision": decision,
            "verified_amount": verified.map(|m| m.amount().to_string()),
            "evidence": evidence,
        });
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let record = ResolveRecord {
            idem: &slot,
            audit: &audit,
            org: view.org,
            decision,
            details: &details,
        };
        // The settlement, the audit row and the idempotency record commit together.
        let outcome = self
            .resolution
            .repo()
            .resolve_audited(op, lease, verified, evidence.clone(), user, &record)
            .await
            .map_err(billing_failure)?;
        match outcome {
            ResolveOutcome::Done { body, .. } => Ok(Resolved {
                body,
                replayed: false,
            }),
            ResolveOutcome::Replay { body } => Ok(Resolved {
                body,
                replayed: true,
            }),
            ResolveOutcome::Mismatch => Err(AdminFailure::IdempotencyMismatch),
            ResolveOutcome::InProgress => Err(AdminFailure::IdempotencyInProgress),
        }
    }

    /// An uncertain operation is taken over only once the worker that held its lease has
    /// certainly stopped (design §8.7: resolving it earlier could cut off a settlement still in
    /// flight). Operations in any other state fall through to the take-over, which refuses them.
    async fn require_worker_gone(&self, op: OperationId, state: &str) -> Result<(), AdminFailure> {
        if state != "uncertain" {
            return Ok(());
        }
        let facts = self
            .reads
            .worker_facts(op)
            .await
            .map_err(failure)?
            .ok_or(AdminFailure::NotFound)?;
        let gone = self
            .worker
            .is_gone(facts.owner, facts.taken_over_at)
            .await
            .map_err(|error| {
                tracing::error!(%error, "the worker of an uncertain operation could not be checked");
                AdminFailure::Persistence
            })?;
        if gone {
            Ok(())
        } else {
            Err(AdminFailure::StateConflict {
                reason: "the worker that held the operation may still be running",
            })
        }
    }

    fn verified(&self, req: &ResolveRequest) -> Result<Option<Money>, AdminFailure> {
        let size = serde_json::to_vec(&req.evidence).map_or(usize::MAX, |bytes| bytes.len());
        if !req.evidence.is_object() || size > EVIDENCE_MAX_BYTES {
            return Err(invalid("evidence", "must be an object of at most 16 KiB"));
        }
        match (&req.verified_amount, req.not_executed) {
            (Some(text), false) => {
                let amount: Decimal = text
                    .parse()
                    .map_err(|_| invalid("verified_amount", "is not a decimal number"))?;
                if amount.is_sign_negative() {
                    return Err(invalid("verified_amount", "must not be negative"));
                }
                Ok(Some(Money::new(amount)))
            }
            (None, true) => Ok(None),
            _ => Err(invalid(
                "verified_amount",
                "give either `verified_amount` or `not_executed: true`",
            )),
        }
    }
}

/// What the HTTP layer needs from billing operations.
pub trait BillingOpsFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        req: ListRequest,
    ) -> impl std::future::Future<Output = Result<OperationPage, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl std::future::Future<Output = Result<OperationView, AdminFailure>> + Send;

    fn resolve(
        &self,
        actor: &Actor,
        id: &str,
        req: ResolveRequest,
        idem_key: &str,
        raw: &Value,
    ) -> impl std::future::Future<Output = Result<Resolved, AdminFailure>> + Send;

    fn capture_rate(
        &self,
        actor: &Actor,
        from: Option<&str>,
        to: Option<&str>,
    ) -> impl std::future::Future<Output = Result<Vec<CaptureCheck>, AdminFailure>> + Send;
}

impl<O, B, I, G> BillingOpsFlows for BillingOpsAdmin<O, B, I, G>
where
    O: BillingOpsRepo + 'static,
    B: BillingRepo + AuditedResolver + 'static,
    I: IdempotencyRepo + 'static,
    G: IdGen + 'static,
{
    async fn list(&self, actor: &Actor, req: ListRequest) -> Result<OperationPage, AdminFailure> {
        BillingOpsAdmin::list(self, actor, req).await
    }

    async fn get(&self, actor: &Actor, id: &str) -> Result<OperationView, AdminFailure> {
        BillingOpsAdmin::get(self, actor, id).await
    }

    async fn resolve(
        &self,
        actor: &Actor,
        id: &str,
        req: ResolveRequest,
        idem_key: &str,
        raw: &Value,
    ) -> Result<Resolved, AdminFailure> {
        BillingOpsAdmin::resolve(self, actor, id, req, idem_key, raw).await
    }

    async fn capture_rate(
        &self,
        actor: &Actor,
        from: Option<&str>,
        to: Option<&str>,
    ) -> Result<Vec<CaptureCheck>, AdminFailure> {
        BillingOpsAdmin::capture_rate(self, actor, from, to).await
    }
}
