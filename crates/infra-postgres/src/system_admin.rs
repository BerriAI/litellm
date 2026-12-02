//! `job_runs`, the warning acknowledgements and the DEFAULT partitions (design §8.11.8, §8.26.6;
//! plan P10 Task 22): `SystemRepo` over PostgreSQL.

use jiff::Timestamp;
use litellm_domain::ids::InstanceId;
use litellm_ports::system_admin::{
    AckKind, DefaultPartitionRows, JobRunRow, SystemRepo, SystemRepoError, WarningAck,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::PgPool;

use crate::ids::{from_uuid, ts_from_micros, ts_to_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgSystemRepo {
    pool: PgPool,
}

impl PgSystemRepo {
    pub fn new(pools: &PgPools) -> PgSystemRepo {
        PgSystemRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> SystemRepoError {
    SystemRepoError::Db(error.to_string())
}

fn at(micros: Option<i64>) -> Result<Option<Timestamp>, SystemRepoError> {
    micros.map(ts_from_micros).transpose().map_err(db)
}

impl SystemRepo for PgSystemRepo {
    async fn job_runs(&self) -> Result<Vec<JobRunRow>, SystemRepoError> {
        sqlx::query!(
            r#"SELECT job_name, leader_epoch, leader_instance_id,
                      (extract(epoch from elected_at) * 1000000)::bigint AS "elected_us?",
                      (extract(epoch from last_started_at) * 1000000)::bigint AS "started_us?",
                      (extract(epoch from last_success_at) * 1000000)::bigint AS "success_us?",
                      last_error, consecutive_failures, total_failures
                 FROM job_runs ORDER BY job_name"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(|r| {
            Ok(JobRunRow {
                job_name: r.job_name,
                leader_epoch: r.leader_epoch,
                leader_instance: r
                    .leader_instance_id
                    .map(|id| InstanceId::new(from_uuid(id))),
                elected_at: at(r.elected_us)?,
                last_started_at: at(r.started_us)?,
                last_success_at: at(r.success_us)?,
                last_error: r.last_error,
                consecutive_failures: r.consecutive_failures,
                total_failures: r.total_failures,
            })
        })
        .collect()
    }

    async fn default_partition_rows(&self) -> Result<Vec<DefaultPartitionRows>, SystemRepoError> {
        let row = sqlx::query!(
            r#"SELECT (SELECT count(*) FROM ONLY spend_events_default) AS "spend_events!",
                      (SELECT count(*) FROM ONLY billing_operations_archive_default) AS "billing_operations_archive!",
                      (SELECT count(*) FROM ONLY event_log_default) AS "event_log!",
                      (SELECT count(*) FROM ONLY event_payloads_default) AS "event_payloads!",
                      (SELECT count(*) FROM ONLY guardrail_results_default) AS "guardrail_results!",
                      (SELECT count(*) FROM ONLY request_logs_default) AS "request_logs!",
                      (SELECT count(*) FROM ONLY request_log_bodies_default) AS "request_log_bodies!",
                      (SELECT count(*) FROM ONLY request_rollups_default) AS "request_rollups!",
                      (SELECT count(*) FROM ONLY tool_call_rollups_default) AS "tool_call_rollups!",
                      (SELECT count(*) FROM ONLY deployment_health_checks_default) AS "deployment_health_checks!""#
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)?;
        let rows = |table: &'static str, n: i64| DefaultPartitionRows {
            table,
            rows: u64::try_from(n).unwrap_or(0),
        };
        Ok(vec![
            rows("spend_events", row.spend_events),
            rows("billing_operations_archive", row.billing_operations_archive),
            rows("event_log", row.event_log),
            rows("event_payloads", row.event_payloads),
            rows("guardrail_results", row.guardrail_results),
            rows("request_logs", row.request_logs),
            rows("request_log_bodies", row.request_log_bodies),
            rows("request_rollups", row.request_rollups),
            rows("tool_call_rollups", row.tool_call_rollups),
            rows(
                "deployment_health_checks",
                row.deployment_health_checks,
            ),
        ])
    }

    async fn active_acks(&self, now: Timestamp) -> Result<Vec<WarningAck>, SystemRepoError> {
        sqlx::query!(
            r#"SELECT warning_id, scope, kind, acked_by,
                      (extract(epoch from until) * 1000000)::bigint AS "until_us!"
                 FROM system_warning_acks
                WHERE until > timestamptz 'epoch' + $1::bigint * interval '1 microsecond'"#,
            ts_to_micros(now)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(|r| {
            Ok(WarningAck {
                warning_id: r.warning_id,
                scope: r.scope,
                kind: if r.kind == "snooze" {
                    AckKind::Snooze
                } else {
                    AckKind::Ignore
                },
                until: ts_from_micros(r.until_us).map_err(db)?,
                acked_by: r.acked_by,
            })
        })
        .collect()
    }

    async fn put_ack(&self, audit: &AuditEntry, ack: &WarningAck) -> Result<(), SystemRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO system_warning_acks (warning_id, scope, kind, acked_by, created_at, until)
             VALUES ($1, $2, $3, $4, now(), timestamptz 'epoch' + $5::bigint * interval '1 microsecond')
             ON CONFLICT (warning_id, scope) DO UPDATE
               SET kind = EXCLUDED.kind, acked_by = EXCLUDED.acked_by,
                   created_at = EXCLUDED.created_at, until = EXCLUDED.until",
            ack.warning_id,
            ack.scope,
            ack.kind.name(),
            ack.acked_by,
            ts_to_micros(ack.until)
        )
        .execute(&mut *tx)
        .await
        .map_err(|error| {
            if error
                .as_database_error()
                .is_some_and(|d| d.is_check_violation())
            {
                SystemRepoError::AckTooLong
            } else {
                db(error)
            }
        })?;
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "system.warning_acknowledged",
                target_kind: "system_warning",
                target_id: ack.warning_id.clone(),
                org: None,
                team: None,
            },
            &json!({"kind": ack.kind.name(), "scope": ack.scope}),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }
}

impl PgSystemRepo {
    /// A round trip to PostgreSQL, for the dependency test.
    pub async fn ping(&self) -> Result<std::time::Duration, SystemRepoError> {
        let started = std::time::Instant::now();
        sqlx::query_scalar!(r#"SELECT 1 AS "one!""#)
            .fetch_one(&self.pool)
            .await
            .map_err(db)?;
        Ok(started.elapsed())
    }
}
