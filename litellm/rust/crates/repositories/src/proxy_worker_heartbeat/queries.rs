pub(super) async fn beat(
    executor: impl sqlx::PgExecutor<'_>,
    worker_id: &str,
    hostname: &str,
    newest_migration: Option<&str>,
    liveness_seconds: i32,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/proxy_worker_heartbeat/queries/beat.sql",
        worker_id,
        hostname,
        newest_migration,
        liveness_seconds
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn prune_heartbeats(
    executor: impl sqlx::PgExecutor<'_>,
    retention_seconds: f64,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/proxy_worker_heartbeat/queries/prune_heartbeats.sql",
        retention_seconds
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn deregister_worker(
    executor: impl sqlx::PgExecutor<'_>,
    worker_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/proxy_worker_heartbeat/queries/deregister_worker.sql",
        worker_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn live_worker_count(
    executor: impl sqlx::PgExecutor<'_>,
    liveness_seconds: f64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/proxy_worker_heartbeat/queries/live_worker_count.sql",
        liveness_seconds
    )
    .fetch_all(executor)
    .await?)
}

#[cfg(test)]
mod tests {
    use crate::test_support::{database_pool, leave_utc};
    use rstest::rstest;
    use sqlx::{PgPool, Postgres, Transaction};
    use std::error::Error as StdError;

    async fn live(tx: &mut Transaction<'_, Postgres>) -> Result<i64, Box<dyn StdError>> {
        let rows = super::live_worker_count(&mut **tx, 60.).await?;
        let result: serde_json::Value = serde_json::from_str(rows[0].0.get())?;
        Ok(result["live_workers"]
            .as_i64()
            .ok_or("missing live count")?)
    }

    #[rstest]
    #[tokio::test]
    #[ignore = "requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database"]
    async fn a_worker_stays_live_across_sessions_with_different_time_zones(
        #[future(awt)] database_pool: Result<PgPool, Box<dyn StdError>>,
    ) -> Result<(), Box<dyn StdError>> {
        let pool = database_pool?;
        let mut tx = pool.begin().await?;
        let baseline = live(&mut tx).await?;
        let first = uuid::Uuid::new_v4().to_string();
        let second = uuid::Uuid::new_v4().to_string();
        super::beat(&mut *tx, &first, "host", None, 60).await?;
        leave_utc(&mut tx).await?;
        assert_eq!(live(&mut tx).await?, baseline + 1);
        super::prune_heartbeats(&mut *tx, 3600.).await?;
        super::beat(&mut *tx, &second, "host", Some("new"), 60).await?;
        assert_eq!(live(&mut tx).await?, baseline + 2);
        #[expect(
            clippy::disallowed_methods,
            reason = "Read test fixture timestamps on the same transaction"
        )]
        let stamped: bool = sqlx::query_scalar(
            r#"SELECT started_at = (now() AT TIME ZONE 'UTC')::timestamp(3)
                  AND newest_migration_stable_since = started_at AND last_heartbeat_at = started_at
               FROM "LiteLLM_ProxyWorkerHeartbeat" WHERE worker_id = $1"#,
        )
        .bind(&second)
        .fetch_one(&mut *tx)
        .await?;
        assert!(stamped);
        assert_eq!(super::deregister_worker(&mut *tx, &second).await?, 1);
        assert_eq!(live(&mut tx).await?, baseline + 1);
        Ok(())
    }
}
