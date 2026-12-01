//! The write points of the operational alerts (plan Task 65b, design §8.22.3 ops group, D26):
//! the job failure watch and the cursor state sweeper, on a real PostgreSQL.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::alerting::{
    EXTERNAL_WRITERS, JOB_FAILED_AFTER, JobFailureWatch, StateAlertSweeper, WRITTEN_HERE,
};
use litellm_domain::alerting::AlertType;
use litellm_infra_postgres::integrations::PgOpsAlertWriter;
use litellm_ports::alerting::{
    AlertWriteError, FailedJob, FailedJobs, OpsAlert, OpsAlertWriter, ProblemCursor, ProblemCursors,
};
use litellm_ports::integration::RepoError;
use ulid::Ulid;

use super::router::World;
use crate::support::bounded;

async fn outbox(w: &World, alert_type: &str) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT metadata->>'summary' AS "summary!" FROM event_outbox
            WHERE kind = 'ops' AND metadata->>'alert_type' = $1 ORDER BY created_seq"#,
        alert_type
    )
    .fetch_all(&w.pool)
    .await
    .unwrap()
}

/// Swallows the first `lost` writes the way the PostgreSQL writer does when its write fails.
struct Lossy {
    inner: Arc<dyn OpsAlertWriter>,
    lost: Mutex<u32>,
}

impl OpsAlertWriter for Lossy {
    fn emit<'a>(&'a self, alert: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async move {
            {
                let mut lost = self.lost.lock().unwrap_or_else(PoisonError::into_inner);
                if *lost > 0 {
                    *lost -= 1;
                    return Ok(());
                }
            }
            self.inner.emit(alert).await
        })
    }
}

struct Refusing;

impl OpsAlertWriter for Refusing {
    fn emit<'a>(&'a self, _alert: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async { Err(AlertWriteError::Db("down".to_owned())) })
    }
}

struct Unreadable;

impl FailedJobs for Unreadable {
    fn failed_jobs(&self, _at_least: u32) -> BoxFuture<'_, Result<Vec<FailedJob>, RepoError>> {
        Box::pin(async { Err(RepoError::Db("down".to_owned())) })
    }
}

impl ProblemCursors for Unreadable {
    fn problem_cursors(&self) -> BoxFuture<'_, Result<Vec<ProblemCursor>, RepoError>> {
        Box::pin(async { Err(RepoError::Db("down".to_owned())) })
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn job_failed_after_three_consecutive_failures_only() {
    bounded(async {
        let w = World::open("ops_job_failed").await;
        let below = i32::try_from(JOB_FAILED_AFTER - 1).unwrap();
        let at = i32::try_from(JOB_FAILED_AFTER).unwrap();
        sqlx::query!(
            "INSERT INTO job_runs (job_name, consecutive_failures) VALUES ('almost_failing', $1), ('failing', $2)",
            below,
            at
        )
        .execute(&w.pool)
        .await
        .unwrap();
        let ops = Arc::new(PgOpsAlertWriter::new(&w.pools, w.clock.clone()));
        let watch = JobFailureWatch::new(w.repo.clone(), ops);

        assert_eq!(watch.check().await, 1);
        let raised = outbox(&w, "job_failed").await;
        assert_eq!(raised.len(), 1);
        assert!(raised[0].contains("failing") && !raised[0].contains("almost"));

        assert_eq!(watch.check().await, 1, "still failing");
        assert_eq!(
            outbox(&w, "job_failed").await.len(),
            1,
            "the type's window keeps one alert"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ops_writer_failure_never_fails_the_caller() {
    bounded(async {
        let watch = JobFailureWatch::new(Arc::new(Unreadable), Arc::new(Refusing));
        assert_eq!(
            watch.check().await,
            0,
            "an unreadable ledger is not a failure of the job"
        );
        let sweeper = StateAlertSweeper::new(Arc::new(Unreadable), Arc::new(Refusing));
        assert_eq!(sweeper.sweep().await, 0);

        let w = World::open("ops_writer_refuses").await;
        sqlx::query!("INSERT INTO job_runs (job_name, consecutive_failures) VALUES ('failing', 5)")
            .execute(&w.pool)
            .await
            .unwrap();
        let watch = JobFailureWatch::new(w.repo.clone(), Arc::new(Refusing));
        assert_eq!(
            watch.check().await,
            1,
            "a refused write does not stop the pass"
        );
        w.close().await;
    })
    .await;
}

async fn cursor(w: &World, name: &str, state: &str) {
    let id = uuid::Uuid::from(Ulid::new());
    sqlx::query!(
        "INSERT INTO integrations (id, scope, kind, name, config, created_by) \
         VALUES ($1, 'global', 'generic_api', $2, '{}', 'test')",
        id,
        name
    )
    .execute(&w.pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO integration_cursors (integration_id, state) VALUES ($1, $2)",
        id,
        state
    )
    .execute(&w.pool)
    .await
    .unwrap();
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn state_sweeper_replays_misconfigured_and_stalled_after_a_lost_write() {
    bounded(async {
        let w = World::open("ops_state_sweeper").await;
        cursor(&w, "broken", "misconfigured").await;
        cursor(&w, "behind", "stalled").await;
        cursor(&w, "fine", "active").await;
        let real: Arc<dyn OpsAlertWriter> =
            Arc::new(PgOpsAlertWriter::new(&w.pools, w.clock.clone()));
        let lossy = Arc::new(Lossy {
            inner: real,
            lost: Mutex::new(2),
        });
        let sweeper = StateAlertSweeper::new(w.repo.clone(), lossy);

        assert_eq!(
            sweeper.sweep().await,
            2,
            "two destinations need an operator"
        );
        assert!(outbox(&w, "integration_misconfigured").await.is_empty());
        assert!(outbox(&w, "integration_stalled").await.is_empty());

        sweeper.sweep().await;
        assert_eq!(outbox(&w, "integration_misconfigured").await.len(), 1);
        assert_eq!(outbox(&w, "integration_stalled").await.len(), 1);

        sweeper.sweep().await;
        assert_eq!(
            outbox(&w, "integration_stalled").await.len(),
            1,
            "a repeat inside the window is one alert"
        );

        w.clock.advance(3600);
        sweeper.sweep().await;
        assert_eq!(outbox(&w, "integration_misconfigured").await.len(), 2);
        assert_eq!(outbox(&w, "integration_stalled").await.len(), 2);
        w.close().await;
    })
    .await;
}

#[test]
fn every_ops_type_has_a_writer_or_a_registered_owner() {
    const OPS: [AlertType; 18] = [
        AlertType::IntegrationMisconfigured,
        AlertType::IntegrationStalled,
        AlertType::GuardrailUnavailable,
        AlertType::JobFailed,
        AlertType::BreakGlassUsed,
        AlertType::UncertainBacklog,
        AlertType::FailedTrackingSpend,
        AlertType::LicenseExpiring,
        AlertType::LicenseGrace,
        AlertType::LicenseOverLimit,
        AlertType::LicenseLapsed,
        AlertType::LicenseClockRollback,
        AlertType::LicenseFeatureBlocked,
        AlertType::LicenseFeatureSkipped,
        AlertType::LicenseUsageDrift,
        AlertType::ScimChangeGuardTripped,
        AlertType::KekRotationBlocked,
        AlertType::RequestLogWriteFailing,
    ];
    let here: BTreeSet<&str> = WRITTEN_HERE.iter().map(|(t, _)| t.name()).collect();
    let elsewhere: BTreeSet<&str> = EXTERNAL_WRITERS.iter().map(|(t, _)| t.name()).collect();
    assert!(here.is_disjoint(&elsewhere), "a type has one owner");
    for alert_type in OPS {
        assert!(
            here.contains(alert_type.name()) || elsewhere.contains(alert_type.name()),
            "{} has no writer and no registered owner",
            alert_type.name()
        );
    }
    assert!(WRITTEN_HERE.iter().all(|(_, writer)| !writer.is_empty()));
    assert!(EXTERNAL_WRITERS.iter().all(|(_, phase)| !phase.is_empty()));
}
