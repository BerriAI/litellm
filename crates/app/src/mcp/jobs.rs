//! The leader-elected jobs of the MCP side (design §8.16): the health check of the servers, the
//! retry of upstream OAuth metadata discovery, the cleanup of OAuth records and the refresh of
//! stored OpenAPI documents. All four are registered on every role and run on the instance that
//! leads them; every write goes through [`McpJobStore`], whose transactions start with the fence
//! of the lease.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::{BoxFuture, join_all};
use jiff::{SignedDuration, Timestamp};
use litellm_domain::ids::McpServerId;
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::server::{ApprovalStatus, UpstreamTransport};
use litellm_ports::clock::Clock;
use litellm_ports::config::McpServerRow;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::mcp_server_ops::{
    HealthErrorClass, HealthStatus, McpJobStore, McpJobStoreError,
};
use litellm_ports::media::DocumentFetcher;
use url::Url;

use super::openapi_specs::{download_document, judge_document};
use super::server_ops::{ProbeTarget, ServerProbe, takes_user_credential};
use crate::jobs::{Job, RunFailure, Schedule};

const MCP_HEALTH_CHECK: JobName = JobName("mcp_health_check");
const MCP_DISCOVERY_RETRY: JobName = JobName("mcp_discovery_retry");
const OAUTH_RECORD_CLEANUP: JobName = JobName("oauth_record_cleanup");
const OPENAPI_SPEC_REFRESH: JobName = JobName("openapi_spec_refresh");

/// How many servers are probed at once.
pub const HEALTH_BATCH: usize = 10;
/// The discovery retry runs every minute; a failing server waits [`DISCOVERY_BACKOFF_BASE`]
/// before its first retry and twice as long after each further failure, up to the cap.
pub const DISCOVERY_PERIOD: Duration = Duration::from_secs(60);
pub const DISCOVERY_BACKOFF_BASE: Duration = Duration::from_secs(60);
pub const DISCOVERY_BACKOFF_CAP: Duration = Duration::from_secs(30 * 60);
pub const OAUTH_CLEANUP_PERIOD: Duration = Duration::from_secs(60 * 60);
/// A registered OAuth client nobody used for this long, and that no grant refers to, is removed.
pub const OAUTH_CLIENT_IDLE: Duration = Duration::from_secs(30 * 24 * 60 * 60);

impl From<McpJobStoreError> for RunFailure {
    fn from(error: McpJobStoreError) -> Self {
        match error {
            McpJobStoreError::Fenced(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::failed(other),
        }
    }
}

/// The servers the jobs look at: those of the configuration snapshot.
pub trait McpServerSource: Send + Sync {
    fn servers(&self) -> Vec<McpServerRow>;
}

fn active(source: &dyn McpServerSource) -> Vec<McpServerRow> {
    source
        .servers()
        .into_iter()
        .filter(|row| row.def.approval_status == ApprovalStatus::Active)
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HealthOutcome {
    status: HealthStatus,
    class: Option<HealthErrorClass>,
}

/// Probes every active server, [`HEALTH_BATCH`] at a time, and stores the class of each result.
/// A server that depends on a user's credential or variables has no user to probe as and reads
/// `unknown`; a stdio server is only asked whether the sandbox runner answers (nothing is
/// started); a spec-backed server has no upstream to ask and reads `unknown`.
pub struct McpHealthCheck<S> {
    pub servers: Arc<dyn McpServerSource>,
    pub probe: Arc<dyn ServerProbe>,
    pub store: S,
    /// Recorded as `checked_by_instance`.
    pub instance: String,
    pub period: Duration,
}

impl<S: McpJobStore> McpHealthCheck<S> {
    async fn check(&self, row: &McpServerRow) -> HealthOutcome {
        let unknown = HealthOutcome {
            status: HealthStatus::Unknown,
            class: None,
        };
        if takes_user_credential(row) {
            return unknown;
        }
        match row.def.transport {
            UpstreamTransport::Openapi => unknown,
            UpstreamTransport::Stdio => {
                if self.probe.runner_reachable().await {
                    HealthOutcome {
                        status: HealthStatus::Reachable,
                        class: None,
                    }
                } else {
                    HealthOutcome {
                        status: HealthStatus::Unhealthy,
                        class: Some(HealthErrorClass::Unreachable),
                    }
                }
            }
            UpstreamTransport::Http | UpstreamTransport::Sse => {
                match self.probe.list_tools(ProbeTarget::Service(row)).await {
                    Ok(_) => HealthOutcome {
                        status: HealthStatus::Healthy,
                        class: None,
                    },
                    Err(failure) => HealthOutcome {
                        status: HealthStatus::Unhealthy,
                        class: Some(failure.class()),
                    },
                }
            }
        }
    }
}

impl<S: McpJobStore> Job for McpHealthCheck<S> {
    fn name(&self) -> JobName {
        MCP_HEALTH_CHECK
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(self.period)
    }

    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let rows = active(self.servers.as_ref());
        for batch in rows.chunks(HEALTH_BATCH) {
            let outcomes = join_all(batch.iter().map(|row| self.check(row))).await;
            for (row, outcome) in batch.iter().zip(outcomes) {
                self.store
                    .record_health(lease, row.id, outcome.status, outcome.class, &self.instance)
                    .await
                    .map_err(|error| {
                        RunFailure::from(error).into_job_error("mcp_health_check_failed")
                    })?;
            }
        }
        tracing::info!(event = "mcp_health_checked", servers = rows.len());
        Ok(())
    }
}

/// What one attempt to discover the OAuth metadata of a server's authorization server found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscoveryOutcome {
    Found,
    Failed,
    /// The server has no registered OAuth client to discover metadata for yet.
    NotApplicable,
}

/// Discovers the OAuth metadata of a server's authorization server, which warms the discovery
/// cache the authorization flows read.
pub trait OauthDiscovery: Send + Sync {
    fn discover<'a>(&'a self, server: &'a McpServerRow) -> BoxFuture<'a, DiscoveryOutcome>;
}

/// The wait before the retry that follows the `failures`-th consecutive failure.
pub fn discovery_backoff(failures: u32) -> Duration {
    let doublings = failures.saturating_sub(1).min(16);
    DISCOVERY_BACKOFF_BASE
        .saturating_mul(1_u32 << doublings)
        .min(DISCOVERY_BACKOFF_CAP)
}

#[derive(Debug, Clone, Copy)]
struct Attempts {
    /// The definition version the attempts were made against: a changed server starts over.
    version: u64,
    settled: bool,
    failures: u32,
    retry_at: Timestamp,
}

/// Retries upstream OAuth metadata discovery with exponential backoff: a server is tried once
/// when first seen, a failing one again after 1, 2, 4, ... minutes (capped), and a found one is
/// left alone until its definition changes. The attempt state lives in this instance: a new
/// leader starts every server over, which costs one extra attempt each.
pub struct McpDiscoveryRetry {
    servers: Arc<dyn McpServerSource>,
    discovery: Arc<dyn OauthDiscovery>,
    clock: Arc<dyn Clock>,
    state: Mutex<HashMap<McpServerId, Attempts>>,
}

impl McpDiscoveryRetry {
    pub fn new(
        servers: Arc<dyn McpServerSource>,
        discovery: Arc<dyn OauthDiscovery>,
        clock: Arc<dyn Clock>,
    ) -> McpDiscoveryRetry {
        McpDiscoveryRetry {
            servers,
            discovery,
            clock,
            state: Mutex::new(HashMap::new()),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, HashMap<McpServerId, Attempts>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn due(&self, rows: Vec<McpServerRow>, now: Timestamp) -> Vec<McpServerRow> {
        let mut state = self.state();
        state.retain(|id, _| rows.iter().any(|row| row.id == *id));
        rows.into_iter()
            .filter(|row| match state.get(&row.id) {
                Some(attempts) if attempts.version == row.version => {
                    !attempts.settled && attempts.retry_at <= now
                }
                _ => true,
            })
            .collect()
    }

    fn record(&self, row: &McpServerRow, outcome: DiscoveryOutcome, now: Timestamp) {
        let mut state = self.state();
        match outcome {
            DiscoveryOutcome::Found => {
                state.insert(
                    row.id,
                    Attempts {
                        version: row.version,
                        settled: true,
                        failures: 0,
                        retry_at: now,
                    },
                );
            }
            DiscoveryOutcome::NotApplicable => {
                state.remove(&row.id);
            }
            DiscoveryOutcome::Failed => {
                let failures = state
                    .get(&row.id)
                    .filter(|attempts| attempts.version == row.version)
                    .map_or(1, |attempts| attempts.failures.saturating_add(1));
                let wait = SignedDuration::try_from(discovery_backoff(failures))
                    .unwrap_or(SignedDuration::MAX);
                state.insert(
                    row.id,
                    Attempts {
                        version: row.version,
                        settled: false,
                        failures,
                        retry_at: now.checked_add(wait).unwrap_or(now),
                    },
                );
            }
        }
    }
}

impl Job for McpDiscoveryRetry {
    fn name(&self) -> JobName {
        MCP_DISCOVERY_RETRY
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(DISCOVERY_PERIOD)
    }

    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        let now = self.clock.now();
        let rows = active(self.servers.as_ref())
            .into_iter()
            .filter(|row| matches!(row.def.auth, UpstreamAuth::Oauth2AuthorizationCode { .. }))
            .collect();
        for row in self.due(rows, now) {
            let outcome = self.discovery.discover(&row).await;
            tracing::info!(
                event = "mcp_oauth_discovery_attempt",
                server = %row.id,
                found = outcome == DiscoveryOutcome::Found
            );
            self.record(&row, outcome, now);
        }
        Ok(())
    }
}

/// Hourly: removes the expired grants of the authorization server, the registered clients that
/// no grant refers to and nobody used for [`OAUTH_CLIENT_IDLE`], and the expired upstream
/// clients no server uses.
pub struct OauthRecordCleanup<S, C> {
    pub store: S,
    pub clock: C,
}

impl<S: McpJobStore, C: Clock> Job for OauthRecordCleanup<S, C> {
    fn name(&self) -> JobName {
        OAUTH_RECORD_CLEANUP
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(OAUTH_CLEANUP_PERIOD)
    }

    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let now = self.clock.now();
        let idle = SignedDuration::try_from(OAUTH_CLIENT_IDLE).map_err(|error| {
            RunFailure::failed(error).into_job_error("oauth_record_cleanup_failed")
        })?;
        let idle_since = now.checked_sub(idle).map_err(|error| {
            RunFailure::failed(error).into_job_error("oauth_record_cleanup_failed")
        })?;
        let purged = self
            .store
            .purge_oauth(lease, now, idle_since)
            .await
            .map_err(|error| {
                RunFailure::from(error).into_job_error("oauth_record_cleanup_failed")
            })?;
        tracing::info!(
            event = "oauth_records_cleaned",
            grants = purged.grants,
            clients = purged.clients,
            upstream_clients = purged.upstream_clients,
            credentials = purged.credentials
        );
        Ok(())
    }
}

/// Fetches the stored OpenAPI documents again from the addresses they came from. The fetch goes
/// through the destination policy of the owner's scope and the size cap; a document is replaced
/// only when it differs and still parses and generates tools. This job and the explicit refresh
/// are the only places a spec address is fetched from.
pub struct OpenApiSpecRefresh<S, F, C> {
    pub store: S,
    pub fetcher: F,
    pub clock: C,
    pub max_bytes: u64,
    pub period: Duration,
}

impl<S: McpJobStore, F: DocumentFetcher, C: Clock> OpenApiSpecRefresh<S, F, C> {
    /// `Ok(true)` when the stored document was replaced.
    async fn refresh_one(
        &self,
        lease: &LeaderLease,
        spec: &litellm_ports::mcp_server_ops::StoredOpenApiSpec,
    ) -> Result<bool, RunFailure> {
        let Some(url) = spec
            .source_url
            .as_deref()
            .and_then(|raw| Url::parse(raw).ok())
        else {
            return Err(RunFailure::failed("the stored address is not a url"));
        };
        let content = download_document(&self.fetcher, spec.owner_org, &url, self.max_bytes)
            .await
            .map_err(RunFailure::failed)?;
        let sha = judge_document(&content, self.max_bytes).map_err(RunFailure::failed)?;
        if sha == spec.content_sha256 {
            return Ok(false);
        }
        Ok(self
            .store
            .refresh_spec(
                lease,
                spec.id,
                &content,
                sha,
                self.clock.now(),
                spec.version,
            )
            .await?)
    }
}

impl<S: McpJobStore, F: DocumentFetcher, C: Clock> Job for OpenApiSpecRefresh<S, F, C> {
    fn name(&self) -> JobName {
        OPENAPI_SPEC_REFRESH
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(self.period)
    }

    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let specs = self.store.refreshable_specs().await.map_err(|error| {
            RunFailure::from(error).into_job_error("openapi_spec_refresh_failed")
        })?;
        let (mut replaced, mut failed) = (0_usize, 0_usize);
        for spec in &specs {
            match self.refresh_one(lease, spec).await {
                Ok(true) => replaced += 1,
                Ok(false) => {}
                Err(RunFailure::Fenced(fenced)) => return Err(fenced),
                Err(RunFailure::Failed(reason)) => {
                    failed += 1;
                    tracing::warn!(
                        event = "openapi_spec_refresh_spec_failed",
                        spec = %spec.id,
                        %reason
                    );
                }
            }
        }
        tracing::info!(
            event = "openapi_specs_refreshed",
            specs = specs.len(),
            replaced,
            failed
        );
        if failed > 0 {
            return Err(
                RunFailure::failed(format!("{failed} of {} documents", specs.len()))
                    .into_job_error("openapi_spec_refresh_failed"),
            );
        }
        Ok(())
    }
}
