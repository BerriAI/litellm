//! Deployment health (design §8.26.6, §8.11.4, §8.14.1; plan P10 Task 21): the history of health
//! checks, a manual check that really calls the upstream, the latest state of every deployment
//! merged with its breaker, the contract pause of a deployment and the K8s pods behind it.
//!
//! Visibility follows the deployment's owner: a platform role sees every deployment, an
//! organization administrator those of its own organizations (design §8.11.4 `P；O`), nobody else
//! any. A deployment that does not exist is `NotFound` only to a caller who could see every
//! deployment, `Forbidden` to everyone else, so ids are not probed across tenants.

use std::future::Future;
use std::net::IpAddr;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::{Action, AdminResource, Caller, RoleScope, Target};
use litellm_domain::ids::{DeploymentId, EventId, OrgId};
use litellm_domain::router::health::HealthState;
use litellm_domain::router::policy::K8sEndpoint;
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::billing::BillingRepo;
use litellm_ports::health::{HealthKey, HealthStore};
pub use litellm_ports::health_log::{CheckSource, HealthCheckEntry, StoredHealthCheck};
use litellm_ports::health_log::{
    DeploymentFacts, DeploymentProbe, HealthCheckReads, HealthHistoryQuery, HealthLogError,
    MAX_ERROR_MESSAGE_BYTES, ManualCheckError, ManualCheckGate,
};
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey, IdempotencyLedger, RequiredPolicy};
use litellm_ports::tenancy::Actor;
use litellm_util::redaction::SecretRedactor;
use serde_json::{Value, json};

use super::failure::{AdminFailure, FieldError};
use super::idempotent::{principal_id, request_digest, resolve};
use super::scope::permit;
use super::tenancy::audit_entry;

/// How often one deployment may be checked by hand.
pub const MANUAL_CHECK_INTERVAL: SignedDuration = SignedDuration::from_secs(60);

/// Looks up the pods behind a K8s Service now, ignoring any cached answer.
pub trait PodLookup: Send + Sync {
    fn fresh_pods(
        &self,
        deployment: DeploymentId,
        endpoint: &K8sEndpoint,
    ) -> BoxFuture<'_, Result<Vec<IpAddr>, String>>;
}

/// A health check row with the breaker state of its deployment where one is known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatestHealth {
    pub check: StoredHealthCheck,
    pub breaker: Option<HealthState>,
}

/// The reply of `GET /deployments/{id}/k8s-pods`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PodsView {
    pub deployment: DeploymentId,
    pub service_host: String,
    pub port: u16,
    pub pod_ips: Vec<IpAddr>,
    pub selection: Value,
    pub error: Option<String>,
}

/// What `GET /deployments/{id}/k8s-pods` answers: the pods, or that the deployment is no K8s Service.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PodsOutcome {
    Pods(PodsView),
    NotK8sService,
}

/// The reply of `GET /deployments/{id}/contract-pause`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PauseView {
    pub paused: bool,
}

pub trait HealthFlows: Send + Sync + 'static {
    fn history(
        &self,
        actor: &Actor,
        query: HistoryRequest,
    ) -> impl Future<Output = Result<Vec<StoredHealthCheck>, AdminFailure>> + Send;

    fn manual_check(
        &self,
        actor: &Actor,
        deployment: DeploymentId,
    ) -> impl Future<Output = Result<HealthCheckEntry, AdminFailure>> + Send;

    fn latest(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<LatestHealth>, AdminFailure>> + Send;

    fn contract_pause(
        &self,
        actor: &Actor,
        deployment: DeploymentId,
    ) -> impl Future<Output = Result<PauseView, AdminFailure>> + Send;

    fn clear_contract_pause(
        &self,
        actor: &Actor,
        deployment: DeploymentId,
        idem_key: Option<&str>,
    ) -> impl Future<Output = Result<(), AdminFailure>> + Send;

    fn k8s_pods(
        &self,
        actor: &Actor,
        deployment: DeploymentId,
    ) -> impl Future<Output = Result<PodsOutcome, AdminFailure>> + Send;
}

/// What a history request asks for; `after` is the position of the last row of the previous page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryRequest {
    pub deployment: DeploymentId,
    pub source: Option<CheckSource>,
    pub from: Option<Timestamp>,
    pub to: Option<Timestamp>,
    pub after: Option<(Timestamp, String)>,
    pub limit: u32,
}

/// What the health use cases are built from.
pub struct HealthParts<R, P, B, I, K, L> {
    pub reads: R,
    pub probe: P,
    pub store: Arc<dyn HealthStore>,
    pub billing: B,
    pub idempotency: I,
    pub pods: K,
    pub limiter: L,
    pub redactor: SecretRedactor,
    /// Where the audit row of a manual check goes.
    pub audit: Arc<dyn AuditSink>,
}

pub struct HealthAdmin<R, P, B, I, K, L> {
    parts: HealthParts<R, P, B, I, K, L>,
}

impl<R, P, B, I, K, L> HealthAdmin<R, P, B, I, K, L> {
    pub fn new(parts: HealthParts<R, P, B, I, K, L>) -> Self {
        HealthAdmin { parts }
    }
}

/// An error message as a health check row keeps it: secret shapes and internal addresses
/// redacted, then cut to [`MAX_ERROR_MESSAGE_BYTES`] on a character boundary.
pub fn bounded_message(redactor: &SecretRedactor, raw: &str) -> String {
    let mut text = redactor.redact(raw);
    if text.len() > MAX_ERROR_MESSAGE_BYTES {
        let mut end = MAX_ERROR_MESSAGE_BYTES;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
    text
}

fn log_failure(error: HealthLogError) -> AdminFailure {
    tracing::error!(%error, "the health check history could not be read");
    AdminFailure::Persistence
}

fn me(actor: &Actor) -> Option<litellm_domain::ids::UserId> {
    match &actor.subject.caller {
        Caller::Session { user } => Some(*user),
        Caller::Key { owner_user, .. } => *owner_user,
        Caller::External { user, .. } => *user,
        Caller::MasterKey => None,
    }
}

impl<R, P, B, I, K, L> HealthAdmin<R, P, B, I, K, L>
where
    R: HealthCheckReads,
    P: DeploymentProbe,
    B: BillingRepo,
    I: IdempotencyLedger,
    K: PodLookup,
    L: ManualCheckGate,
{
    /// The deployment with the answer to whether `action` is allowed on it.
    async fn facts_for(
        &self,
        actor: &Actor,
        id: DeploymentId,
        action: &Action,
    ) -> Result<DeploymentFacts, AdminFailure> {
        let Some(facts) = self.parts.reads.deployment(id).await.map_err(log_failure)? else {
            return match permit(actor, action, &Target::default()) {
                Ok(()) => Err(AdminFailure::NotFound),
                Err(denied) => Err(denied),
            };
        };
        let target = Target {
            org: facts.org,
            ..Target::default()
        };
        permit(actor, action, &target)?;
        Ok(facts)
    }

    pub async fn history(
        &self,
        actor: &Actor,
        q: HistoryRequest,
    ) -> Result<Vec<StoredHealthCheck>, AdminFailure> {
        self.facts_for(actor, q.deployment, &Action::Read(AdminResource::Health))
            .await?;
        if let (Some(from), Some(to)) = (q.from, q.to)
            && from > to
        {
            return Err(AdminFailure::Validation {
                fields: vec![FieldError {
                    path: "from".to_owned(),
                    reason: "must not be after `to`".to_owned(),
                }],
            });
        }
        self.parts
            .reads
            .history(&HealthHistoryQuery {
                deployment: q.deployment,
                source: q.source,
                from: q.from,
                to: q.to,
                after: q.after,
                limit: q.limit,
            })
            .await
            .map_err(log_failure)
    }

    /// A real call against the deployment, at most once a minute each. The window is one atomic
    /// `SET NX PX` in the shared store, so it holds across instances; when the store cannot
    /// answer, the check is refused (fail closed: a check is a billed upstream call). A check that
    /// ran writes one audit row (user ruling 2026-12-04); a refused one writes none.
    pub async fn manual_check(
        &self,
        actor: &Actor,
        id: DeploymentId,
    ) -> Result<HealthCheckEntry, AdminFailure> {
        let facts = self.facts_for(actor, id, &Action::RunHealthCheck).await?;
        match self
            .parts
            .limiter
            .try_acquire(id, MANUAL_CHECK_INTERVAL)
            .await
            .map_err(log_failure)?
        {
            None => {}
            Some(retry_after) => return Err(AdminFailure::RateLimited { retry_after }),
        }
        let entry = self.parts.probe
            .check(id, actor.audit_id.clone())
            .await
            .map_err(|error| match error {
                ManualCheckError::NotFound => AdminFailure::NotFound,
                ManualCheckError::Unprepared(reason) => AdminFailure::InvalidRequest {
                    reason: self.parts.redactor.redact(&format!("the deployment cannot be checked: {reason}")),
                },
                ManualCheckError::Failed(reason) => {
                    tracing::error!(%reason, deployment = %id, "a manual health check could not be accounted");
                    AdminFailure::Persistence
                }
            })?;
        self.record_manual_check(actor, &facts, &entry).await;
        Ok(entry)
    }

    /// The audit row of a manual check that ran. The upstream call is made and billed already, so
    /// a failed write is logged and the check row is still returned.
    async fn record_manual_check(
        &self,
        actor: &Actor,
        facts: &DeploymentFacts,
        entry: &HealthCheckEntry,
    ) {
        let base = audit_entry(actor, EventId::new(ulid::Ulid::new()));
        let row = AuditEntry {
            id: base.id,
            actor_kind: base.actor_kind,
            actor_id: base.actor_id,
            action: "deployment.health_check",
            target_kind: "deployment",
            target_id: facts.id.to_string(),
            org: facts.org,
            details: json!({"source": "manual", "status": entry.status}),
        };
        if self.parts.audit.record(row).await.is_err() {
            tracing::error!(event = "manual_health_check_audit_failed", deployment = %facts.id);
        }
    }

    /// The most recent check of every deployment the caller may see, with its breaker state.
    pub async fn latest(&self, actor: &Actor) -> Result<Vec<LatestHealth>, AdminFailure> {
        let read = Action::Read(AdminResource::Health);
        let orgs: Option<Vec<OrgId>> = if permit(actor, &read, &Target::default()).is_ok() {
            None
        } else {
            let own: Vec<OrgId> = actor
                .subject
                .grants
                .iter()
                .filter_map(|grant| match grant.scope {
                    RoleScope::Org(org) => Some(org),
                    _ => None,
                })
                .filter(|org| {
                    permit(
                        actor,
                        &read,
                        &Target {
                            org: Some(*org),
                            ..Target::default()
                        },
                    )
                    .is_ok()
                })
                .collect();
            if own.is_empty() {
                return Err(AdminFailure::Forbidden);
            }
            Some(own)
        };
        let rows = self.parts.reads.latest(orgs).await.map_err(log_failure)?;
        let keys: Vec<HealthKey> = rows
            .iter()
            .map(|row| HealthKey {
                deployment: row.entry.deployment_id,
                captured: None,
                org: None,
            })
            .collect();
        let states = match self.parts.store.snapshot(&keys).await {
            Ok(states) => states.into_iter().map(Some).collect(),
            Err(error) => {
                tracing::warn!(%error, "the breaker states could not be read; the rows carry none");
                vec![None; rows.len()]
            }
        };
        Ok(rows
            .into_iter()
            .zip(states)
            .map(|(check, breaker)| LatestHealth { check, breaker })
            .collect())
    }

    pub async fn contract_pause(
        &self,
        actor: &Actor,
        id: DeploymentId,
    ) -> Result<PauseView, AdminFailure> {
        self.facts_for(actor, id, &Action::Read(AdminResource::BillingOperations))
            .await?;
        let paused = self
            .parts
            .billing
            .contract_pauses()
            .await
            .map_err(|error| {
                tracing::error!(%error, "the contract pauses could not be read");
                AdminFailure::Persistence
            })?;
        Ok(PauseView {
            paused: paused.contains(&id),
        })
    }

    /// Lifts the contract pause of a deployment (`billing:resolve`); a deployment with no pause
    /// is a no-op. The ledger writes the audit row of the clearing itself.
    pub async fn clear_contract_pause(
        &self,
        actor: &Actor,
        id: DeploymentId,
        idem_key: Option<&str>,
    ) -> Result<(), AdminFailure> {
        self.facts_for(actor, id, &Action::ResolveBilling).await?;
        let user = me(actor).ok_or(AdminFailure::Forbidden)?;
        let key = resolve(RequiredPolicy::Required, idem_key)?
            .ok_or(AdminFailure::IdempotencyKeyRequired)?;
        let record = IdempotencyKey {
            principal_id: principal_id(actor),
            key,
            request_sha256: request_digest(
                "deployment-clear-contract-pause",
                Some(&id.to_string()),
                &json!({}),
            ),
        };
        match self.parts.idempotency.begin(&record).await {
            Err(error) => {
                tracing::error!(%error, "the idempotency claim of a pause clearing failed");
                return Err(AdminFailure::Persistence);
            }
            Ok(IdemOutcome::Mismatch) => return Err(AdminFailure::IdempotencyMismatch),
            Ok(IdemOutcome::Replay { status: 0, .. }) => {
                return Err(AdminFailure::IdempotencyInProgress);
            }
            Ok(IdemOutcome::Replay { .. }) => return Ok(()),
            Ok(IdemOutcome::Fresh) => {}
        }
        if let Err(error) = self.parts.billing.clear_contract_pause(id, user).await {
            tracing::error!(%error, deployment = %id, "a contract pause could not be cleared");
            if let Err(release) = self.parts.idempotency.abandon(&record).await {
                tracing::error!(%release, "an idempotency record could not be released");
            }
            return Err(AdminFailure::Persistence);
        }
        self.parts.idempotency
            .complete(&record, 200, &json!({"deployment_id": id}))
            .await
            .map_err(|error| {
                tracing::error!(%error, "the idempotency record of a pause clearing was not completed");
                AdminFailure::Persistence
            })
    }

    /// The pods behind a K8s Service deployment from a lookup made now. Platform roles only: the
    /// pod addresses are infrastructure facts.
    pub async fn k8s_pods(
        &self,
        actor: &Actor,
        id: DeploymentId,
    ) -> Result<PodsOutcome, AdminFailure> {
        permit(
            actor,
            &Action::Read(AdminResource::Deployments),
            &Target::default(),
        )?;
        let facts = self
            .parts
            .reads
            .deployment(id)
            .await
            .map_err(log_failure)?
            .ok_or(AdminFailure::NotFound)?;
        let Some(endpoint) = facts.k8s else {
            return Ok(PodsOutcome::NotK8sService);
        };
        let (pod_ips, error) = match self.parts.pods.fresh_pods(id, &endpoint).await {
            Ok(ips) => (ips, None),
            Err(reason) => (Vec::new(), Some(self.parts.redactor.redact(&reason))),
        };
        Ok(PodsOutcome::Pods(PodsView {
            deployment: id,
            service_host: endpoint.service_host.clone(),
            port: endpoint.port.get(),
            pod_ips,
            selection: serde_json::to_value(endpoint.selection).unwrap_or(Value::Null),
            error,
        }))
    }
}

impl<R, P, B, I, K, L> HealthFlows for HealthAdmin<R, P, B, I, K, L>
where
    R: HealthCheckReads + 'static,
    P: DeploymentProbe + 'static,
    B: BillingRepo + 'static,
    I: IdempotencyLedger + 'static,
    K: PodLookup + 'static,
    L: ManualCheckGate + 'static,
{
    async fn history(
        &self,
        actor: &Actor,
        query: HistoryRequest,
    ) -> Result<Vec<StoredHealthCheck>, AdminFailure> {
        HealthAdmin::history(self, actor, query).await
    }

    async fn manual_check(
        &self,
        actor: &Actor,
        deployment: DeploymentId,
    ) -> Result<HealthCheckEntry, AdminFailure> {
        HealthAdmin::manual_check(self, actor, deployment).await
    }

    async fn latest(&self, actor: &Actor) -> Result<Vec<LatestHealth>, AdminFailure> {
        HealthAdmin::latest(self, actor).await
    }

    async fn contract_pause(
        &self,
        actor: &Actor,
        deployment: DeploymentId,
    ) -> Result<PauseView, AdminFailure> {
        HealthAdmin::contract_pause(self, actor, deployment).await
    }

    async fn clear_contract_pause(
        &self,
        actor: &Actor,
        deployment: DeploymentId,
        idem_key: Option<&str>,
    ) -> Result<(), AdminFailure> {
        HealthAdmin::clear_contract_pause(self, actor, deployment, idem_key).await
    }

    async fn k8s_pods(
        &self,
        actor: &Actor,
        deployment: DeploymentId,
    ) -> Result<PodsOutcome, AdminFailure> {
        HealthAdmin::k8s_pods(self, actor, deployment).await
    }
}
