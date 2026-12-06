//! The product telemetry reports (design §8.23.12, ruling 130): the leader's retention purge.

use litellm_ports::jobs::{JobError, LeaderLease};
use litellm_ports::telemetry_reports::{TelemetryReportStore, TelemetryReportStoreError};
use sqlx::PgPool;

use crate::ids::ts_to_micros;
use crate::jobs::fence;
use crate::pools::PgPools;

/// The reports; the leader's purge runs on the jobs pool.
#[derive(Debug, Clone)]
pub struct PgTelemetryReportStore {
    jobs: PgPool,
}

impl PgTelemetryReportStore {
    pub fn new(pools: &PgPools) -> PgTelemetryReportStore {
        PgTelemetryReportStore {
            jobs: pools.jobs().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> TelemetryReportStoreError {
    TelemetryReportStoreError::Db(error.to_string())
}

fn fenced(error: JobError) -> TelemetryReportStoreError {
    match error {
        JobError::Fenced { mine, current } => TelemetryReportStoreError::Fenced { mine, current },
        other => db(other),
    }
}

impl TelemetryReportStore for PgTelemetryReportStore {
    async fn purge_before(
        &self,
        lease: &LeaderLease,
        cutoff: jiff::Timestamp,
    ) -> Result<u64, TelemetryReportStoreError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease).await.map_err(fenced)?;
        let purged = sqlx::query!(
            "DELETE FROM telemetry_reports
             WHERE created_at < timestamptz 'epoch' + $1::bigint * interval '1 microsecond'",
            ts_to_micros(cutoff),
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        tx.commit().await.map_err(db)?;
        Ok(purged)
    }
}
