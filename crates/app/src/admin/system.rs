//! System resources (design §8.11.8, §8.26.6, §8.13; plan P10 Task 22): warnings and their
//! acknowledgements, instances, dependencies, secret backends, egress addresses, the KEK
//! rotation and the leader job runs. Reads belong to platform roles that read the system
//! resource; every write, and every probe that reaches out, to platform administrators. No
//! organization role reaches any of it, and no secret material is ever part of a reply.

use std::collections::BTreeSet;
use std::future::Future;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::{Action, AdminResource, Target};
use litellm_domain::ids::EventId;
use litellm_domain::secret_ref::SecretRef;
use litellm_ports::audit::{AuditEntry as StandaloneAudit, AuditSink};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::ops::{InstanceHeartbeat, InstanceRegistry};
use litellm_ports::secrets::{KekState, KekStore, KekStoreError, SecretError, SecretProbe};
use litellm_ports::system_admin::{
    DefaultPartitionRows, SystemProbe, SystemRepo, SystemRepoError, WarningAck,
};
use litellm_ports::tenancy::Actor;
use serde_json::json;
use sha2::{Digest, Sha256};

use super::failure::{AdminFailure, FieldError};
use super::scope::permit;
use super::tenancy::audit_entry;
use crate::platform::{allowed, reached_orgs};
pub use litellm_ports::secrets::KekId;
pub use litellm_ports::system_admin::{AckKind, DependencyStatus, JobRunRow};

/// The longest an acknowledgement silences a warning.
pub const MAX_ACK: SignedDuration = SignedDuration::from_hours(30 * 24);
const LICENSE_EXPIRY_SOON: SignedDuration = SignedDuration::from_hours(30 * 24);
const LICENSE_EXPIRY_IMMINENT: SignedDuration = SignedDuration::from_hours(7 * 24);
const ACK_SCOPE: &str = "platform";

/// Turns the cumulative drop count into the drops of the last `window` (design §8.26.6, "request
/// logs are being dropped"): it keeps the samples of the window plus the one just before it as the
/// baseline. A count that stays at or below `threshold` in the window reads as zero.
#[derive(Debug)]
pub struct DropWindow {
    window: std::time::Duration,
    threshold: u64,
    samples: std::collections::VecDeque<(std::time::Instant, u64)>,
}

impl DropWindow {
    /// Starts from `total` as of `now`, so drops before the start never count.
    pub fn new(
        window: std::time::Duration,
        threshold: u64,
        now: std::time::Instant,
        total: u64,
    ) -> Self {
        DropWindow {
            window,
            threshold,
            samples: std::collections::VecDeque::from([(now, total)]),
        }
    }

    /// Records `total` as of `now` and returns the drops inside the window when they exceed the
    /// threshold, else zero.
    pub fn observe(&mut self, now: std::time::Instant, total: u64) -> u64 {
        self.samples.push_back((now, total));
        while self.samples.len() > 1
            && self
                .samples
                .get(1)
                .is_some_and(|(at, _)| now.saturating_duration_since(*at) >= self.window)
        {
            self.samples.pop_front();
        }
        let base = self.samples.front().map_or(total, |(_, count)| *count);
        let dropped = total.saturating_sub(base);
        if dropped > self.threshold { dropped } else { 0 }
    }
}

/// A secret backend of the bootstrap configuration and the canary reference its operator named
/// (`health_reference`): the one reference a connection test may ask the backend for. No request
/// ever names a reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecretBackendTarget {
    pub name: &'static str,
    pub canary: Option<SecretRef>,
}

fn error_class(error: &SecretError) -> &'static str {
    match error {
        SecretError::NotFound => "not_found",
        SecretError::Denied => "denied",
        SecretError::BackendNotConfigured(_) => "backend_not_configured",
        SecretError::Malformed(_) => "malformed",
        SecretError::Integrity(_) => "integrity",
        SecretError::Transport(_) => "transport",
    }
}

/// The status of each secret backend. Without `test`, and for a backend that has no canary, the
/// answer rests on the configuration alone and says so (`reachable` is never set from it). With
/// `test` and a canary the backend is asked for the canary now, without the read cache; the result
/// is the outcome, the failure class and the latency, never the value or a backend message.
pub async fn probe_secret_backends<P: SecretProbe>(
    probe: &P,
    targets: &[SecretBackendTarget],
    test: bool,
) -> Vec<DependencyStatus> {
    let mut statuses = Vec::with_capacity(targets.len());
    for target in targets {
        let (reachable, latency_ms, failure, basis) = match (&target.canary, test) {
            (Some(canary), true) => {
                let started = std::time::Instant::now();
                let outcome = probe.probe(canary).await;
                let took = u64::try_from(started.elapsed().as_millis()).ok();
                match outcome {
                    Ok(()) => (Some(true), took, None, "canary"),
                    Err(error) => {
                        tracing::warn!(
                            event = "secret_backend_canary_failed",
                            backend = target.name,
                            class = error_class(&error)
                        );
                        (Some(false), took, Some(error_class(&error)), "canary")
                    }
                }
            }
            (Some(_), false) => (None, None, None, "canary"),
            (None, _) => (None, None, None, "configuration_only"),
        };
        statuses.push(DependencyStatus {
            name: target.name,
            configured: true,
            reachable,
            latency_ms,
            error_class: failure,
            basis,
        });
    }
    statuses
}

/// What the warnings are computed from; every field is a fact, not a decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpsSnapshot {
    pub now: Timestamp,
    pub license_expires_at: Option<Timestamp>,
    pub redis_degraded: bool,
    /// KEKs of the rotation target that some live instance does not hold yet.
    pub kek_undistributed: Vec<KekId>,
    pub default_partition_rows: Vec<DefaultPartitionRows>,
    pub dropped_request_logs: Option<u64>,
    pub break_glass_enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Info,
    Warning,
    Critical,
}

impl Severity {
    pub fn name(self) -> &'static str {
        match self {
            Severity::Info => "info",
            Severity::Warning => "warning",
            Severity::Critical => "critical",
        }
    }
}

/// One condition that needs an operator. Warnings are never stored: the `id` is the kind and a
/// stable fingerprint of the facts, so the same condition has the same id every time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemWarning {
    pub id: String,
    pub kind: &'static str,
    pub severity: Severity,
    pub message: String,
}

fn warning(
    kind: &'static str,
    fingerprint: &str,
    severity: Severity,
    message: String,
) -> SystemWarning {
    let digest = hex::encode(Sha256::digest(fingerprint.as_bytes()));
    SystemWarning {
        id: format!("{kind}:{}", &digest[..12]),
        kind,
        severity,
        message,
    }
}

/// Every condition that holds in `s`.
pub fn compute_warnings(s: &OpsSnapshot) -> Vec<SystemWarning> {
    let mut out = Vec::new();
    if let Some(expires) = s.license_expires_at {
        let left = expires.duration_since(s.now);
        if left <= LICENSE_EXPIRY_IMMINENT {
            out.push(warning(
                "license_expires_7d",
                "license",
                Severity::Critical,
                "the license expires within 7 days".to_owned(),
            ));
        } else if left <= LICENSE_EXPIRY_SOON {
            out.push(warning(
                "license_expires_30d",
                "license",
                Severity::Warning,
                "the license expires within 30 days".to_owned(),
            ));
        }
    }
    if s.redis_degraded {
        out.push(warning(
            "redis_degraded",
            "redis",
            Severity::Critical,
            "Redis is unreachable; shared limits, sessions and caches are degraded".to_owned(),
        ));
    }
    for kek in &s.kek_undistributed {
        out.push(warning(
            "kek_not_distributed",
            &kek.0,
            Severity::Warning,
            format!("the KEK `{}` is not loaded by every live instance", kek.0),
        ));
    }
    for partition in s.default_partition_rows.iter().filter(|p| p.rows > 0) {
        out.push(warning(
            "default_partition_has_rows",
            partition.table,
            Severity::Warning,
            format!(
                "{} rows of `{}` are in its DEFAULT partition",
                partition.rows, partition.table
            ),
        ));
    }
    if s.dropped_request_logs.is_some_and(|dropped| dropped > 0) {
        out.push(warning(
            "request_logs_dropping",
            "request_logs",
            Severity::Warning,
            "request log rows are being dropped".to_owned(),
        ));
    }
    if s.break_glass_enabled {
        out.push(warning(
            "break_glass_enabled",
            "break_glass",
            Severity::Warning,
            "break-glass administration with the master key is enabled".to_owned(),
        ));
    }
    out
}

/// The rotation state with the KEKs each live instance holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KekView {
    pub state: KekState,
    pub instances: Vec<(String, BTreeSet<KekId>)>,
}

pub trait SystemFlows: Send + Sync + 'static {
    fn warnings(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<SystemWarning>, AdminFailure>> + Send;

    fn acknowledge(
        &self,
        actor: &Actor,
        warning_id: &str,
        kind: AckKind,
        until: Timestamp,
    ) -> impl Future<Output = Result<(), AdminFailure>> + Send;

    fn instances(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<InstanceHeartbeat>, AdminFailure>> + Send;

    fn dependencies(
        &self,
        actor: &Actor,
        test: bool,
    ) -> impl Future<Output = Result<Vec<DependencyStatus>, AdminFailure>> + Send;

    fn secret_backends(
        &self,
        actor: &Actor,
        test: bool,
    ) -> impl Future<Output = Result<Vec<DependencyStatus>, AdminFailure>> + Send;

    fn egress_ips(&self, actor: &Actor) -> Result<Vec<String>, AdminFailure>;

    fn kek(&self, actor: &Actor) -> impl Future<Output = Result<KekView, AdminFailure>> + Send;

    fn rotate_kek(
        &self,
        actor: &Actor,
        target: KekId,
    ) -> impl Future<Output = Result<KekState, AdminFailure>> + Send;

    fn job_runs(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<JobRunRow>, AdminFailure>> + Send;
}

pub struct SystemService<R, K, I, P, A, C, G> {
    repo: R,
    kek: K,
    instances: I,
    probe: P,
    audit: A,
    clock: C,
    ids: G,
}

impl<R, K, I, P, A, C, G> SystemService<R, K, I, P, A, C, G> {
    pub fn new(repo: R, kek: K, instances: I, probe: P, audit: A, clock: C, ids: G) -> Self {
        SystemService {
            repo,
            kek,
            instances,
            probe,
            audit,
            clock,
            ids,
        }
    }
}

fn repo_failure(error: SystemRepoError) -> AdminFailure {
    match error {
        SystemRepoError::AckTooLong => AdminFailure::Validation {
            fields: vec![FieldError {
                path: "until".to_owned(),
                reason: "at most 30 days".to_owned(),
            }],
        },
        SystemRepoError::Db(text) => {
            tracing::error!(error = %text, "a system administration read or write failed");
            AdminFailure::Persistence
        }
    }
}

impl<R, K, I, P, A, C, G> SystemService<R, K, I, P, A, C, G>
where
    R: SystemRepo,
    K: KekStore,
    I: InstanceRegistry,
    P: SystemProbe,
    A: AuditSink,
    C: Clock,
    G: IdGen,
{
    fn read(&self, actor: &Actor) -> Result<(), AdminFailure> {
        permit(
            actor,
            &Action::Read(AdminResource::System),
            &Target::default(),
        )
    }

    fn write(&self, actor: &Actor) -> Result<(), AdminFailure> {
        permit(
            actor,
            &Action::Write(AdminResource::System),
            &Target::default(),
        )
    }

    async fn live(&self) -> Result<Vec<InstanceHeartbeat>, AdminFailure> {
        self.instances
            .live_instances(self.probe.heartbeat_ttl())
            .await
            .map_err(|error| {
                tracing::error!(%error, "the live instances could not be read");
                AdminFailure::Persistence
            })
    }

    async fn kek_state(&self) -> Result<KekState, AdminFailure> {
        self.kek.state().await.map_err(|error| {
            tracing::error!(%error, "the kek state could not be read");
            AdminFailure::Persistence
        })
    }

    async fn snapshot(&self) -> Result<OpsSnapshot, AdminFailure> {
        let state = self.kek_state().await?;
        let live = self.live().await?;
        let kek_undistributed = state
            .target
            .into_iter()
            .filter(|target| live.iter().any(|hb| !hb.kek_ids.contains(target)))
            .collect();
        Ok(OpsSnapshot {
            now: self.clock.now(),
            license_expires_at: self.probe.license_expires_at(),
            redis_degraded: self.probe.redis_degraded(),
            kek_undistributed,
            default_partition_rows: self
                .repo
                .default_partition_rows()
                .await
                .map_err(repo_failure)?,
            dropped_request_logs: self.probe.dropped_request_logs(),
            break_glass_enabled: self.probe.break_glass_enabled(),
        })
    }

    async fn current_warnings(&self) -> Result<Vec<SystemWarning>, AdminFailure> {
        Ok(compute_warnings(&self.snapshot().await?))
    }

    async fn audit_standalone(
        &self,
        actor: &Actor,
        action: &'static str,
        target_id: String,
        details: serde_json::Value,
    ) -> Result<(), AdminFailure> {
        let who = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.audit
            .record(StandaloneAudit {
                id: who.id,
                actor_kind: who.actor_kind,
                actor_id: who.actor_id,
                action,
                target_kind: "system",
                target_id,
                org: None,
                details,
            })
            .await
            .map_err(|error| {
                tracing::error!(%error, "a system administration audit row was not written");
                AdminFailure::Persistence
            })
    }

    /// The warnings in force: those no acknowledgement still silences.
    pub async fn warnings(&self, actor: &Actor) -> Result<Vec<SystemWarning>, AdminFailure> {
        self.read(actor)?;
        let acked: BTreeSet<String> = self
            .repo
            .active_acks(self.clock.now())
            .await
            .map_err(repo_failure)?
            .into_iter()
            .filter(|ack| ack.scope == ACK_SCOPE)
            .map(|ack| ack.warning_id)
            .collect();
        Ok(self
            .current_warnings()
            .await?
            .into_iter()
            .filter(|w| !acked.contains(&w.id))
            .collect())
    }

    /// Silences a warning that holds now until `until`, at most 30 days away. An id that names no
    /// current warning is not found: nothing can be acknowledged ahead of time.
    pub async fn acknowledge(
        &self,
        actor: &Actor,
        warning_id: &str,
        kind: AckKind,
        until: Timestamp,
    ) -> Result<(), AdminFailure> {
        self.write(actor)?;
        let now = self.clock.now();
        if until <= now || until.duration_since(now) > MAX_ACK {
            return Err(AdminFailure::Validation {
                fields: vec![FieldError {
                    path: "until".to_owned(),
                    reason: "must be in the future and at most 30 days away".to_owned(),
                }],
            });
        }
        if !self
            .current_warnings()
            .await?
            .iter()
            .any(|w| w.id == warning_id)
        {
            return Err(AdminFailure::NotFound);
        }
        let ack = WarningAck {
            warning_id: warning_id.to_owned(),
            scope: ACK_SCOPE.to_owned(),
            kind,
            until,
            acked_by: actor.audit_id.clone(),
        };
        self.repo
            .put_ack(&audit_entry(actor, EventId::new(self.ids.ulid())), &ack)
            .await
            .map_err(repo_failure)
    }

    pub async fn instances(&self, actor: &Actor) -> Result<Vec<InstanceHeartbeat>, AdminFailure> {
        self.read(actor)?;
        self.live().await
    }

    pub async fn dependencies(
        &self,
        actor: &Actor,
        test: bool,
    ) -> Result<Vec<DependencyStatus>, AdminFailure> {
        if test {
            self.write(actor)?;
        } else {
            self.read(actor)?;
        }
        Ok(self.probe.dependencies(test).await)
    }

    pub async fn secret_backends(
        &self,
        actor: &Actor,
        test: bool,
    ) -> Result<Vec<DependencyStatus>, AdminFailure> {
        if test {
            self.write(actor)?;
        } else {
            self.read(actor)?;
        }
        Ok(self.probe.secret_backends(test).await)
    }

    /// The gateway's egress addresses: for a holder of `system:read`, and for whoever writes MCP
    /// servers in some organization, who needs them to allowlist its upstreams (ruling 139).
    pub fn egress_ips(&self, actor: &Actor) -> Result<Vec<String>, AdminFailure> {
        let writes_mcp_servers = reached_orgs(actor, AdminResource::McpServers)
            .into_iter()
            .any(|org| allowed(actor, Action::Write(AdminResource::McpServers), Some(org)));
        if !writes_mcp_servers {
            self.read(actor)?;
        }
        Ok(self.probe.egress_ips())
    }

    pub async fn kek(&self, actor: &Actor) -> Result<KekView, AdminFailure> {
        self.read(actor)?;
        Ok(KekView {
            state: self.kek_state().await?,
            instances: self
                .live()
                .await?
                .into_iter()
                .map(|hb| (hb.instance.to_string(), hb.kek_ids))
                .collect(),
        })
    }

    /// Starts a rotation toward `target`, which must be a KEK of the bootstrap configuration this
    /// instance holds; the rotation itself is the leader jobs' work.
    pub async fn rotate_kek(&self, actor: &Actor, target: KekId) -> Result<KekState, AdminFailure> {
        self.write(actor)?;
        if !self.probe.loaded_keks().contains(&target) {
            return Err(AdminFailure::Validation {
                fields: vec![FieldError {
                    path: "target_kek_id".to_owned(),
                    reason: "is not a KEK of the bootstrap configuration".to_owned(),
                }],
            });
        }
        let state = self.kek.request_rotation(&target).await.map_err(|error| match error {
            KekStoreError::InvalidTransition(reason) => {
                tracing::warn!(%reason, "a kek rotation request hit an invalid state transition");
                AdminFailure::StateConflict {
                    reason: "the rotation cannot start in the current key state",
                }
            }
            other => {
                tracing::error!(error = %other, "a kek rotation request failed");
                AdminFailure::Persistence
            }
        })?;
        self.audit_standalone(
            actor,
            "kek.rotation_requested",
            target.0.clone(),
            json!({"target": target.0}),
        )
        .await?;
        Ok(state)
    }

    pub async fn job_runs(&self, actor: &Actor) -> Result<Vec<JobRunRow>, AdminFailure> {
        permit(
            actor,
            &Action::Read(AdminResource::JobRuns),
            &Target::default(),
        )?;
        self.repo.job_runs().await.map_err(repo_failure)
    }
}

impl<R, K, I, P, A, C, G> SystemFlows for SystemService<R, K, I, P, A, C, G>
where
    R: SystemRepo + 'static,
    K: KekStore + 'static,
    I: InstanceRegistry + 'static,
    P: SystemProbe + 'static,
    A: AuditSink + 'static,
    C: Clock + 'static,
    G: IdGen + 'static,
{
    async fn warnings(&self, actor: &Actor) -> Result<Vec<SystemWarning>, AdminFailure> {
        SystemService::warnings(self, actor).await
    }

    async fn acknowledge(
        &self,
        actor: &Actor,
        warning_id: &str,
        kind: AckKind,
        until: Timestamp,
    ) -> Result<(), AdminFailure> {
        SystemService::acknowledge(self, actor, warning_id, kind, until).await
    }

    async fn instances(&self, actor: &Actor) -> Result<Vec<InstanceHeartbeat>, AdminFailure> {
        SystemService::instances(self, actor).await
    }

    async fn dependencies(
        &self,
        actor: &Actor,
        test: bool,
    ) -> Result<Vec<DependencyStatus>, AdminFailure> {
        SystemService::dependencies(self, actor, test).await
    }

    async fn secret_backends(
        &self,
        actor: &Actor,
        test: bool,
    ) -> Result<Vec<DependencyStatus>, AdminFailure> {
        SystemService::secret_backends(self, actor, test).await
    }

    fn egress_ips(&self, actor: &Actor) -> Result<Vec<String>, AdminFailure> {
        SystemService::egress_ips(self, actor)
    }

    async fn kek(&self, actor: &Actor) -> Result<KekView, AdminFailure> {
        SystemService::kek(self, actor).await
    }

    async fn rotate_kek(&self, actor: &Actor, target: KekId) -> Result<KekState, AdminFailure> {
        SystemService::rotate_kek(self, actor, target).await
    }

    async fn job_runs(&self, actor: &Actor) -> Result<Vec<JobRunRow>, AdminFailure> {
        SystemService::job_runs(self, actor).await
    }
}
