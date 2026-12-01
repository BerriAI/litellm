//! Asynchronous spend exports (design §8.11 exports, §8.16; plan P10 Task 25, OD-6, OD-7): the
//! request side (create, read, open for download) and the two leader-elected jobs (`spend_export`
//! builds queued exports from the replica, `spend_export_cleanup` drops expired artifacts).
//!
//! An export is the rollup rows of one organization, so only a caller that reads the whole
//! organization may ask for one; the artifact is visible to its requester and to callers that
//! read the whole organization, and to nobody else.

use std::time::Duration;

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{EventId, OrgId};
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdempotencyKey, principal_id};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::spend_exports::{
    ClaimedExport, ExportEncoders, ExportEnd, ExportError, ExportFormat, NewExport,
    SpendExportJobRepo, SpendExportRepo,
};
use litellm_ports::tenancy::Actor;
use serde_json::Value;
use ulid::Ulid;

pub use litellm_ports::spend_exports::{CreateOutcome, ExportView};

use super::failure::{AdminFailure, FieldError};
use super::idempotent::request_digest;
use super::spend::{MAX_SPAN_DAYS, window};
use super::tenancy::audit_entry;
use crate::jobs::{Job, Schedule};

/// Seconds a caller is told to wait when its organization runs the most exports it may.
const RETRY_AFTER_SECONDS: u64 = 10;
/// Rows read from the replica per page.
const PAGE_ROWS: u32 = 5_000;
const SPEND_EXPORT: JobName = JobName("spend_export");
const SPEND_EXPORT_CLEANUP: JobName = JobName("spend_export_cleanup");
const SPEND_EXPORT_PERIOD: Duration = Duration::from_secs(10);
const CLEANUP_AT: jiff::civil::Time = jiff::civil::Time::constant(3, 30, 0, 0);

/// `POST /spend/exports` as the caller sent it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateExport {
    pub org_id: String,
    pub format: String,
    pub from: String,
    pub to: String,
}

fn invalid(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

fn failed(error: ExportError) -> AdminFailure {
    match error {
        ExportError::TooManyActive => AdminFailure::RateLimited {
            retry_after: RETRY_AFTER_SECONDS,
        },
        ExportError::IdempotencyMismatch => AdminFailure::IdempotencyMismatch,
        ExportError::InProgress => AdminFailure::IdempotencyInProgress,
        other @ (ExportError::Fenced(_) | ExportError::Persistence(_)) => {
            tracing::error!(error = %other, "a spend export request failed");
            AdminFailure::Persistence
        }
    }
}

pub struct ExportAdmin<E, G> {
    repo: E,
    ids: G,
}

impl<E: SpendExportRepo, G: IdGen> ExportAdmin<E, G> {
    pub fn new(repo: E, ids: G) -> Self {
        ExportAdmin { repo, ids }
    }

    /// Whether the caller reads every row of `org`: platform-wide, or through an organization
    /// grant. A team, project or own-object grant does not.
    fn reads_whole_org(actor: &Actor, org: OrgId) -> bool {
        let covered = match visible_scope(&actor.subject, AdminResource::Spend) {
            VisibleScope::Platform => true,
            VisibleScope::Orgs(orgs) | VisibleScope::Scoped { orgs, .. } => orgs.contains(&org),
            _ => false,
        };
        covered
            && authorize(
                &actor.subject,
                &Action::Read(AdminResource::Spend),
                &Target {
                    org: Some(org),
                    ..Target::default()
                },
            ) == Decision::Allow
    }

    /// Queues an export; a retry of the same request answers the same export.
    pub async fn create(
        &self,
        actor: &Actor,
        req: CreateExport,
        idem_key: &str,
        raw: &Value,
    ) -> Result<CreateOutcome, AdminFailure> {
        let org: OrgId = req
            .org_id
            .parse()
            .map_err(|_| invalid("org_id", "is not an organization id"))?;
        let format = ExportFormat::parse(&req.format)
            .ok_or_else(|| invalid("format", "is csv or parquet"))?;
        let (from, to) = window(Some(&req.from), Some(&req.to), MAX_SPAN_DAYS)?;
        if matches!(
            visible_scope(&actor.subject, AdminResource::Spend),
            VisibleScope::Nothing
        ) {
            return Err(AdminFailure::Forbidden);
        }
        if !Self::reads_whole_org(actor, org) {
            return Err(AdminFailure::NotFound);
        }
        let new = NewExport {
            id: self.ids.ulid(),
            org,
            requested_by: principal_id(actor),
            format,
            from: from.to_string(),
            to: to.to_string(),
        };
        let idem = IdempotencyKey {
            principal_id: principal_id(actor),
            key: idem_key.to_owned(),
            request_sha256: request_digest("spend-export-create", None, raw),
        };
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo.create(&new, &idem, &audit).await.map_err(failed)
    }

    /// The export `id` when the caller may see it; everyone else gets 404.
    pub async fn get(&self, actor: &Actor, id: &str) -> Result<ExportView, AdminFailure> {
        let id: Ulid = id.parse().map_err(|_| AdminFailure::NotFound)?;
        let view = self
            .repo
            .get(id)
            .await
            .map_err(failed)?
            .ok_or(AdminFailure::NotFound)?;
        // Authority is checked now, on every read: being the requester is not enough once the
        // org-wide spend role that allowed the export is gone. Only org-wide readers create
        // exports, so the artifact is visible to the callers that still read the whole org.
        let org_reader = view
            .org
            .is_some_and(|org| Self::reads_whole_org(actor, org));
        if org_reader {
            Ok(view)
        } else {
            Err(AdminFailure::NotFound)
        }
    }

    /// The export a download streams: visible, succeeded and not expired.
    pub async fn open(&self, actor: &Actor, id: &str) -> Result<ExportView, AdminFailure> {
        let view = self.get(actor, id).await?;
        if view.state == "succeeded" {
            Ok(view)
        } else {
            Err(AdminFailure::StateConflict {
                reason: "the export has no artifact to download",
            })
        }
    }

    /// The chunk `seq` of an export `open` accepted.
    pub async fn chunk(&self, id: Ulid, seq: i32) -> Result<Option<Vec<u8>>, AdminFailure> {
        self.repo.chunk(id, seq).await.map_err(failed)
    }
}

/// What the HTTP layer needs from exports.
pub trait ExportFlows: Send + Sync + 'static {
    fn create(
        &self,
        actor: &Actor,
        req: CreateExport,
        idem_key: &str,
        raw: &Value,
    ) -> impl std::future::Future<Output = Result<CreateOutcome, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl std::future::Future<Output = Result<ExportView, AdminFailure>> + Send;

    fn open(
        &self,
        actor: &Actor,
        id: &str,
    ) -> impl std::future::Future<Output = Result<ExportView, AdminFailure>> + Send;

    fn chunk(
        &self,
        id: Ulid,
        seq: i32,
    ) -> impl std::future::Future<Output = Result<Option<Vec<u8>>, AdminFailure>> + Send;
}

impl<E, G> ExportFlows for ExportAdmin<E, G>
where
    E: SpendExportRepo + 'static,
    G: IdGen + 'static,
{
    async fn create(
        &self,
        actor: &Actor,
        req: CreateExport,
        idem_key: &str,
        raw: &Value,
    ) -> Result<CreateOutcome, AdminFailure> {
        ExportAdmin::create(self, actor, req, idem_key, raw).await
    }

    async fn get(&self, actor: &Actor, id: &str) -> Result<ExportView, AdminFailure> {
        ExportAdmin::get(self, actor, id).await
    }

    async fn open(&self, actor: &Actor, id: &str) -> Result<ExportView, AdminFailure> {
        ExportAdmin::open(self, actor, id).await
    }

    async fn chunk(&self, id: Ulid, seq: i32) -> Result<Option<Vec<u8>>, AdminFailure> {
        ExportAdmin::chunk(self, id, seq).await
    }
}

/// The result of one step of an export: a fenced lease ends the run, anything else fails only
/// that export.
enum Step {
    Fenced(JobError),
    Failed(&'static str, String),
}

impl Step {
    fn of(code: &'static str, error: ExportError) -> Step {
        match error {
            ExportError::Fenced(fenced) => Step::Fenced(fenced),
            other => Step::Failed(code, other.to_string()),
        }
    }
}

fn job_error(error: ExportError) -> JobError {
    match error {
        ExportError::Fenced(fenced) => fenced,
        other => JobError::Job(format!("spend_export_failed: {other}")),
    }
}

/// Builds queued exports (leader-elected, admin only): reads the organization's rollup rows
/// from the replica page by page, cuts them into gzip chunks and stores each chunk; more than
/// `max_rows` rows end the export as `failed` with `row_cap_exceeded` (OD-7).
pub struct SpendExportJob<R, E> {
    pub repo: R,
    pub encoders: E,
    pub max_rows: u64,
}

impl<R: SpendExportJobRepo, E: ExportEncoders> SpendExportJob<R, E> {
    async fn build(&self, lease: &LeaderLease, export: &ClaimedExport) -> Result<ExportEnd, Step> {
        let mut encoder = self
            .encoders
            .encoder(export.format)
            .map_err(|e| Step::Failed("encode_failed", e.to_string()))?;
        let (mut seq, mut rows, mut bytes) = (0_i32, 0_i64, 0_i64);
        let mut after = None;
        loop {
            let page = self
                .repo
                .read_rows(export, after.as_ref(), PAGE_ROWS)
                .await
                .map_err(|e| Step::of("read_failed", e))?;
            let Some(last) = page.last() else { break };
            let next = last.position();
            let page_len = page.len();
            rows = rows.saturating_add(i64::try_from(page_len).unwrap_or(i64::MAX));
            if u64::try_from(rows).unwrap_or(u64::MAX) > self.max_rows {
                return Ok(ExportEnd::Failed {
                    code: "row_cap_exceeded",
                });
            }
            let chunks = encoder
                .push(&page)
                .map_err(|e| Step::Failed("encode_failed", e.to_string()))?;
            self.store(lease, export.id, &mut seq, &mut bytes, chunks)
                .await?;
            after = Some(next);
            if page_len < usize::try_from(PAGE_ROWS).unwrap_or(usize::MAX) {
                break;
            }
        }
        let tail = encoder
            .finish()
            .map_err(|e| Step::Failed("encode_failed", e.to_string()))?;
        self.store(lease, export.id, &mut seq, &mut bytes, tail)
            .await?;
        Ok(ExportEnd::Succeeded { rows, bytes })
    }

    async fn store(
        &self,
        lease: &LeaderLease,
        id: Ulid,
        seq: &mut i32,
        bytes: &mut i64,
        chunks: Vec<Vec<u8>>,
    ) -> Result<(), Step> {
        for chunk in chunks {
            self.repo
                .append_chunk(lease, id, *seq, &chunk)
                .await
                .map_err(|e| Step::of("store_failed", e))?;
            *seq += 1;
            *bytes = bytes.saturating_add(i64::try_from(chunk.len()).unwrap_or(i64::MAX));
        }
        Ok(())
    }

    async fn run_export(
        &self,
        lease: &LeaderLease,
        export: &ClaimedExport,
    ) -> Result<(), JobError> {
        let end = match self.build(lease, export).await {
            Ok(end) => end,
            Err(Step::Fenced(fenced)) => return Err(fenced),
            Err(Step::Failed(code, cause)) => {
                tracing::error!(event = "spend_export_failed", export = %export.id, code, %cause);
                ExportEnd::Failed { code }
            }
        };
        self.repo
            .finish(lease, export.id, &end)
            .await
            .map_err(job_error)?;
        tracing::info!(event = "spend_export_finished", export = %export.id, ?end);
        Ok(())
    }
}

impl<R: SpendExportJobRepo, E: ExportEncoders> Job for SpendExportJob<R, E> {
    fn name(&self) -> JobName {
        SPEND_EXPORT
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(SPEND_EXPORT_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let requeued = self.repo.requeue_running(lease).await.map_err(job_error)?;
        if requeued > 0 {
            tracing::warn!(event = "spend_export_requeued", requeued);
        }
        while let Some(export) = self.repo.claim_next(lease).await.map_err(job_error)? {
            self.run_export(lease, &export).await?;
        }
        Ok(())
    }
}

/// Daily cleanup (leader-elected, admin only): drops the chunks of exports past `expires_at`
/// (seven days after the request) and marks them `expired`. Only `spend_export_chunks` belongs
/// to it; the retention of other platform tables is P9's `platform_retention`.
pub struct SpendExportCleanup<R> {
    pub repo: R,
}

impl<R: SpendExportJobRepo> Job for SpendExportCleanup<R> {
    fn name(&self) -> JobName {
        SPEND_EXPORT_CLEANUP
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(CLEANUP_AT)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let expired = self.repo.expire(lease).await.map_err(job_error)?;
        if expired > 0 {
            tracing::info!(event = "spend_exports_expired", expired);
        }
        Ok(())
    }
}
