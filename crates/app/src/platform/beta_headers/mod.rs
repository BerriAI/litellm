//! The Anthropic beta header catalog (design §8.23.19): reloading it on demand, its refresh
//! schedule and the scheduled refresh. The catalog is a second versioned document kind beside the
//! price catalog; a version is activated only when it parses, passes the shrink guard and differs
//! from the active one, so a bad document never replaces the last good version.
//!
//! The permission is the one of the catalog: `catalog:write` for reload and schedule changes,
//! `catalog:read` for the status, all at a global target.

mod job;

use bytes::Bytes;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::catalog::beta_headers::{self, Catalog};
use litellm_domain::ids::{CatalogVersionId, EventId};
use litellm_ports::catalog::{
    BetaHeaderRepo, BetaHeaderSchedule, CatalogSource, CatalogStore, DocKind, DocumentSummary,
};
use litellm_ports::clock::IdGen;
use litellm_ports::tenancy::Actor;

pub use job::BetaHeadersRefreshJob;

use crate::admin::failure::AdminFailure;
use crate::admin::pricing::{field, permit_global, store_failure};
use crate::admin::tenancy::audit_entry;

/// Longest refresh interval a schedule may name (one year).
pub const MAX_INTERVAL_HOURS: u32 = 8760;

/// How a fetched document is judged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BetaHeaderLimits {
    /// A document listing fewer than this share (per mille) of the active version's entries is
    /// refused.
    pub min_retained_permille: u32,
}

/// What is stored of `catalog` besides its bytes.
pub fn summary_of(catalog: &Catalog) -> DocumentSummary {
    DocumentSummary {
        content_sha256: catalog.content_sha256().to_owned(),
        entry_count: catalog.entry_count(),
        load_report: catalog.load_report(),
    }
}

/// A fetched document that parsed and passed the shrink guard.
pub(crate) struct Candidate {
    pub(crate) raw: Bytes,
    pub(crate) url: String,
    pub(crate) catalog: Catalog,
}

/// Fetches the source and checks the document against the active version's entry count. The
/// reason of a failure carries no URL or response body.
pub(crate) async fn fetch_candidate<S: CatalogSource>(
    source: &S,
    active_entries: Option<usize>,
    limits: BetaHeaderLimits,
) -> Result<Candidate, String> {
    let fetched = source.fetch().await.map_err(|error| error.to_string())?;
    let catalog = beta_headers::parse(&fetched.bytes).map_err(|issue| issue.to_string())?;
    beta_headers::check_integrity(&catalog, active_entries, limits.min_retained_permille)
        .map_err(|error| error.to_string())?;
    Ok(Candidate {
        raw: fetched.bytes,
        url: fetched.url,
        catalog,
    })
}

/// When the next fetch of `schedule` is due: one interval after the last attempt, at once when
/// there was none since the schedule was set.
pub fn next_run(schedule: &BetaHeaderSchedule) -> Timestamp {
    match schedule.last_run_at {
        Some(last) => last
            .checked_add(SignedDuration::from_hours(i64::from(
                schedule.interval_hours,
            )))
            .unwrap_or(Timestamp::MAX),
        None => schedule.updated_at,
    }
}

/// What a reload did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReloadOutcome {
    /// The source serves the document that is active already.
    Unchanged,
    Activated(CatalogVersionId),
}

/// `GET .../schedule/status`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduleStatus {
    pub scheduled: bool,
    pub interval_hours: Option<u32>,
    pub last_run: Option<Timestamp>,
    pub last_error: Option<String>,
    pub next_run: Option<Timestamp>,
}

pub struct BetaHeaderAdmin<R, K, S, G> {
    repo: R,
    store: K,
    /// `None` when no remote source is configured or the gateway runs on the built-in document
    /// only (offline mode, local switch).
    source: Option<S>,
    limits: BetaHeaderLimits,
    ids: G,
}

impl<R, K, S, G> BetaHeaderAdmin<R, K, S, G>
where
    R: BetaHeaderRepo,
    K: CatalogStore,
    S: CatalogSource,
    G: IdGen,
{
    pub fn new(repo: R, store: K, source: Option<S>, limits: BetaHeaderLimits, ids: G) -> Self {
        Self {
            repo,
            store,
            source,
            limits,
            ids,
        }
    }

    fn audit(&self, actor: &Actor) -> litellm_ports::tenancy::AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    fn source(&self) -> Result<&S, AdminFailure> {
        self.source.as_ref().ok_or(AdminFailure::InvalidRequest {
            reason: "no remote beta header catalog source is configured".to_owned(),
        })
    }

    /// Fetches the source now and activates the document when it is sound and new. Any failure
    /// keeps the active version.
    pub async fn reload(&self, actor: &Actor) -> Result<ReloadOutcome, AdminFailure> {
        permit_global(actor, Action::Write(AdminResource::Catalog))?;
        let source = self.source()?;
        let active = self
            .store
            .active(DocKind::BetaHeaders)
            .await
            .map_err(store_failure)?;
        let previous = active
            .as_ref()
            .map(|meta| usize::try_from(meta.entry_count))
            .transpose()
            .map_err(|_| AdminFailure::Persistence)?;
        let candidate = fetch_candidate(source, previous, self.limits)
            .await
            .map_err(|reason| {
                tracing::warn!(event = "beta_headers_reload_failed", %reason);
                AdminFailure::UpstreamUnavailable
            })?;
        if active
            .as_ref()
            .is_some_and(|meta| meta.content_sha256 == candidate.catalog.content_sha256())
        {
            return Ok(ReloadOutcome::Unchanged);
        }
        self.repo
            .insert_remote(
                &self.audit(actor),
                &candidate.raw,
                &summary_of(&candidate.catalog),
                &candidate.url,
            )
            .await
            .map(ReloadOutcome::Activated)
            .map_err(store_failure)
    }

    /// Schedules a refresh every `interval_hours`.
    pub async fn set_schedule(
        &self,
        actor: &Actor,
        interval_hours: u32,
    ) -> Result<ScheduleStatus, AdminFailure> {
        permit_global(actor, Action::Write(AdminResource::Catalog))?;
        if !(1..=MAX_INTERVAL_HOURS).contains(&interval_hours) {
            return Err(field(
                "interval_hours",
                &format!("must be between 1 and {MAX_INTERVAL_HOURS}"),
            ));
        }
        self.source()?;
        self.repo
            .set_schedule(&self.audit(actor), interval_hours)
            .await
            .map_err(store_failure)?;
        self.read_status().await
    }

    /// Removes the schedule; the job then never fetches.
    pub async fn clear_schedule(&self, actor: &Actor) -> Result<ScheduleStatus, AdminFailure> {
        permit_global(actor, Action::Write(AdminResource::Catalog))?;
        self.repo
            .clear_schedule(&self.audit(actor))
            .await
            .map_err(store_failure)?;
        self.read_status().await
    }

    pub async fn status(&self, actor: &Actor) -> Result<ScheduleStatus, AdminFailure> {
        permit_global(actor, Action::Read(AdminResource::Catalog))?;
        self.read_status().await
    }

    async fn read_status(&self) -> Result<ScheduleStatus, AdminFailure> {
        let schedule = self.repo.schedule().await.map_err(store_failure)?;
        Ok(match schedule {
            None => ScheduleStatus {
                scheduled: false,
                interval_hours: None,
                last_run: None,
                last_error: None,
                next_run: None,
            },
            Some(schedule) => ScheduleStatus {
                scheduled: true,
                interval_hours: Some(schedule.interval_hours),
                last_run: schedule.last_run_at,
                next_run: Some(next_run(&schedule)),
                last_error: schedule.last_error,
            },
        })
    }
}

/// What the HTTP layer needs from the beta header catalog.
pub trait BetaHeaderFlows: Send + Sync + 'static {
    fn reload(
        &self,
        actor: &Actor,
    ) -> impl std::future::Future<Output = Result<ReloadOutcome, AdminFailure>> + Send;

    fn set_schedule(
        &self,
        actor: &Actor,
        interval_hours: u32,
    ) -> impl std::future::Future<Output = Result<ScheduleStatus, AdminFailure>> + Send;

    fn clear_schedule(
        &self,
        actor: &Actor,
    ) -> impl std::future::Future<Output = Result<ScheduleStatus, AdminFailure>> + Send;

    fn status(
        &self,
        actor: &Actor,
    ) -> impl std::future::Future<Output = Result<ScheduleStatus, AdminFailure>> + Send;
}

impl<R, K, S, G> BetaHeaderFlows for BetaHeaderAdmin<R, K, S, G>
where
    R: BetaHeaderRepo + 'static,
    K: CatalogStore + 'static,
    S: CatalogSource + 'static,
    G: IdGen + 'static,
{
    async fn reload(&self, actor: &Actor) -> Result<ReloadOutcome, AdminFailure> {
        BetaHeaderAdmin::reload(self, actor).await
    }

    async fn set_schedule(
        &self,
        actor: &Actor,
        interval_hours: u32,
    ) -> Result<ScheduleStatus, AdminFailure> {
        BetaHeaderAdmin::set_schedule(self, actor, interval_hours).await
    }

    async fn clear_schedule(&self, actor: &Actor) -> Result<ScheduleStatus, AdminFailure> {
        BetaHeaderAdmin::clear_schedule(self, actor).await
    }

    async fn status(&self, actor: &Actor) -> Result<ScheduleStatus, AdminFailure> {
        BetaHeaderAdmin::status(self, actor).await
    }
}
