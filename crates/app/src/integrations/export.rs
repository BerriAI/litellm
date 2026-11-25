//! The scheduled finops exports (design §8.19.1 FinOps): one led job walks the enabled
//! destinations whose kind delivers on a schedule and exports, oldest first, the windows each of
//! them is due for. A window is a UTC day of organization rollups ([`plan`] decides which are
//! due). The next window is derived from the destination's latest done run in `export_runs` and
//! `(integration, window start)` is the idempotency key, so a rerun or a second instance never
//! exports a done window twice and a failure ends the destination's turn without moving its high
//! water. A global destination receives the organizations that consented to it, an organization
//! destination its own rows, any narrower scope is not exported.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::ids::{IntegrationId, OrgId};
use litellm_domain::integrations::binding::endpoint_of;
use litellm_domain::integrations::export::{
    Cadence, DEFAULT_BACKFILL_DAYS, DayWindow, MAX_BACKFILL_DAYS, plan, with_open_day,
};
use litellm_domain::integrations::{DeliveryMode, IntegrationScope};
use litellm_ports::clock::Clock;
use litellm_ports::egress::{DriverRegistry, EgressProvider};
use litellm_ports::integration::{
    DeliveryCx, DeliveryEntitlement, ExportOutcome, ExportRequestStore, ExportRequested,
    ExportRowSource, ExportRunStore, ExportStoreError, ExportWindow, IntegrationRecord,
    IntegrationRepo, ResolvedConfig,
};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use serde_json::Value;

use super::admin::{ExportRunError, ExportRunner};
use super::entitlement::{permits, scope_key};
use super::secret_opener::IntegrationSecrets;
use crate::jobs::{Job, Schedule};

/// A destination has one job slot for all of them: [`JobName`] is a static name, so the
/// destinations are walked inside one run instead of getting one job each.
pub const EXPORT_JOB: JobName = JobName("finops_export");

/// How often the job looks for due windows; each destination's own cadence decides which of
/// those looks export.
pub const EXPORT_CHECK_EVERY: Duration = Duration::from_secs(300);

/// The collaborators that are not repositories.
pub struct ExportServices {
    pub drivers: Arc<dyn DriverRegistry>,
    pub egress: Arc<dyn EgressProvider>,
    pub secrets: Arc<dyn IntegrationSecrets>,
    pub entitlement: Arc<dyn DeliveryEntitlement>,
    pub clock: Arc<dyn Clock>,
}

pub struct ExportJob {
    integrations: Arc<dyn IntegrationRepo>,
    runs: Arc<dyn ExportRunStore>,
    rows: Arc<dyn ExportRowSource>,
    requests: Option<Arc<dyn ExportRequestStore>>,
    svc: ExportServices,
}

struct Settings {
    cadence: Cadence,
    backfill_days: u32,
}

/// What a destination's configuration says about its schedule: `cadence` (`hourly` or `daily`,
/// the kind's default otherwise) and `backfill_days` (days before today a destination without a
/// run starts at, at most [`MAX_BACKFILL_DAYS`]).
fn settings(rec: &IntegrationRecord) -> Option<Settings> {
    let cadence = match rec.config.get("cadence") {
        None | Some(Value::Null) => Cadence::default_for(rec.kind),
        Some(value) => Cadence::from_name(value.as_str()?)?,
    };
    let backfill_days = match rec.config.get("backfill_days") {
        None | Some(Value::Null) => DEFAULT_BACKFILL_DAYS,
        Some(value) => u32::try_from(value.as_u64()?)
            .ok()
            .filter(|days| *days <= MAX_BACKFILL_DAYS)?,
    };
    Some(Settings {
        cadence,
        backfill_days,
    })
}

fn failed(error: ExportStoreError) -> JobError {
    match error {
        ExportStoreError::Fenced(fenced) => fenced,
        ExportStoreError::Db(reason) => JobError::Job(format!("finops_export: {reason}")),
    }
}

impl ExportJob {
    pub fn new(
        integrations: Arc<dyn IntegrationRepo>,
        runs: Arc<dyn ExportRunStore>,
        rows: Arc<dyn ExportRowSource>,
        svc: ExportServices,
    ) -> Self {
        Self {
            integrations,
            runs,
            rows,
            requests: None,
            svc,
        }
    }

    pub fn with_requests(mut self, requests: Arc<dyn ExportRequestStore>) -> Self {
        self.requests = Some(requests);
        self
    }

    async fn audience(&self, rec: &IntegrationRecord) -> Result<Option<BTreeSet<OrgId>>, JobError> {
        match rec.scope {
            IntegrationScope::Global => self
                .integrations
                .consenting_orgs(rec.id)
                .await
                .map(Some)
                .map_err(|error| JobError::Job(format!("finops_export: {error}"))),
            IntegrationScope::Org(org) => Ok(Some(BTreeSet::from([org]))),
            IntegrationScope::Team { .. } | IntegrationScope::Key { .. } => Ok(None),
        }
    }

    async fn export_destination(
        &self,
        lease: &LeaderLease,
        rec: &IntegrationRecord,
        forced: bool,
        now: Timestamp,
    ) -> Result<(), JobError> {
        if !permits(
            self.svc.entitlement.as_ref(),
            rec.kind,
            &scope_key(&rec.scope),
        ) {
            return Ok(());
        }
        let Some(driver) = self.svc.drivers.export(rec.kind) else {
            tracing::warn!(event = "export_no_driver", integration = %rec.id, kind = rec.kind.id());
            return Ok(());
        };
        let Some(settings) = settings(rec) else {
            tracing::warn!(event = "export_bad_schedule", integration = %rec.id);
            return Ok(());
        };
        let Some(orgs) = self.audience(rec).await? else {
            tracing::warn!(event = "export_scope_unsupported", integration = %rec.id);
            return Ok(());
        };
        let Some(endpoint) = endpoint_of(&rec.config) else {
            tracing::warn!(event = "export_no_endpoint", integration = %rec.id);
            return Ok(());
        };
        let secrets = match self.svc.secrets.open(rec).await {
            Ok(secrets) => secrets,
            Err(error) => {
                tracing::warn!(event = "export_secrets_unavailable", integration = %rec.id, %error);
                return Ok(());
            }
        };
        let egress = match self
            .svc
            .egress
            .egress_for(&rec.scope, &endpoint, rec.credential_id)
        {
            Ok(egress) => egress,
            Err(error) => {
                tracing::warn!(event = "export_egress_refused", integration = %rec.id, ?error);
                return Ok(());
            }
        };
        let cfg = ResolvedConfig {
            id: rec.id,
            kind: rec.kind,
            scope: rec.scope,
            config: rec.config.clone(),
            secrets,
        };
        let last = self.runs.last_done(rec.id).await.map_err(failed)?;
        let mut windows = plan(now, last, settings.cadence, settings.backfill_days);
        if forced {
            windows = with_open_day(now, windows);
        }
        for planned in windows {
            let window = planned.window;
            let refresh = last.is_some_and(|done| done.window.start == window.start);
            let taken = self
                .runs
                .claim(lease, rec.id, window, refresh, self.svc.clock.now())
                .await
                .map_err(failed)?;
            if !taken {
                return Ok(());
            }
            let outcome = self
                .export_window(&cfg, egress.as_ref(), &driver, window, &orgs)
                .await;
            let ended = match &outcome {
                Ok(rows) => ExportOutcome::Done { rows: *rows },
                Err(reason) => {
                    tracing::warn!(event = "export_failed", integration = %rec.id, %reason);
                    ExportOutcome::Failed
                }
            };
            self.runs
                .finish(lease, rec.id, window, ended, self.svc.clock.now())
                .await
                .map_err(failed)?;
            if outcome.is_err() {
                return Ok(());
            }
        }
        Ok(())
    }

    async fn export_window(
        &self,
        cfg: &ResolvedConfig,
        egress: &dyn litellm_ports::egress::Egress,
        driver: &Arc<dyn litellm_ports::integration::ExportDriver>,
        window: DayWindow,
        orgs: &BTreeSet<OrgId>,
    ) -> Result<u64, String> {
        let rows = self
            .rows
            .org_rows(window, Some(orgs))
            .await
            .map_err(|error| error.to_string())?;
        let cx = DeliveryCx {
            cfg,
            egress,
            now: self.svc.clock.now(),
        };
        let receipt = driver
            .export(
                &cx,
                ExportWindow {
                    from: window.start,
                    to: window.end,
                },
                &rows,
            )
            .await
            .map_err(|error| format!("{error:?}"))?;
        Ok(receipt.rows)
    }
}

impl Job for ExportJob {
    fn name(&self) -> JobName {
        EXPORT_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(EXPORT_CHECK_EVERY)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let now = self.svc.clock.now();
        let destinations = self
            .integrations
            .list()
            .await
            .map_err(|error| JobError::Job(format!("finops_export: {error}")))?;
        let forced = match &self.requests {
            Some(requests) => requests.take(lease).await.map_err(failed)?,
            None => Vec::new(),
        };
        for rec in destinations
            .iter()
            .filter(|rec| rec.enabled && rec.kind.delivery() == DeliveryMode::Scheduled)
        {
            self.export_destination(lease, rec, forced.contains(&rec.id), now)
                .await?;
        }
        Ok(())
    }
}

/// The manual export run: queues a request that the export job takes under its leader lease, so
/// it works from any instance. The run itself happens on the leader's next pass.
pub struct QueuedExportRunner {
    integrations: Arc<dyn IntegrationRepo>,
    requests: Arc<dyn ExportRequestStore>,
    clock: Arc<dyn Clock>,
}

impl QueuedExportRunner {
    pub fn new(
        integrations: Arc<dyn IntegrationRepo>,
        requests: Arc<dyn ExportRequestStore>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self {
            integrations,
            requests,
            clock,
        }
    }

    async fn queue(&self, id: IntegrationId) -> Result<(), ExportRunError> {
        let record = self
            .integrations
            .by_id(id)
            .await
            .map_err(|_| ExportRunError::Unavailable)?
            .ok_or(ExportRunError::NotScheduled)?;
        if record.kind.delivery() != DeliveryMode::Scheduled {
            return Err(ExportRunError::NotScheduled);
        }
        match self
            .requests
            .request(id, self.clock.now())
            .await
            .map_err(|_| ExportRunError::Unavailable)?
        {
            ExportRequested::Queued => Ok(()),
            ExportRequested::Running => Err(ExportRunError::Running),
        }
    }
}

impl ExportRunner for QueuedExportRunner {
    fn run_now(&self, integration: IntegrationId) -> BoxFuture<'_, Result<(), ExportRunError>> {
        Box::pin(self.queue(integration))
    }
}
