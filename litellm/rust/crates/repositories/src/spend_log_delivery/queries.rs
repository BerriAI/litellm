pub(super) async fn has_delivery(
    executor: impl sqlx::PgExecutor<'_>,
    delivery_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_delivery/queries/has_delivery.sql",
        delivery_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn reclaim_deliveries(
    executor: impl sqlx::PgExecutor<'_>,
    snapshot: &serde_json::value::RawValue,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_delivery/queries/reclaim_deliveries.sql",
        sqlx::types::Json(snapshot) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn defer_deliveries(
    executor: impl sqlx::PgExecutor<'_>,
    snapshot: &serde_json::value::RawValue,
    error_label: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/spend_log_delivery/queries/defer_deliveries.sql",
        sqlx::types::Json(snapshot) as _,
        error_label
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn record_failure(
    executor: impl sqlx::PgExecutor<'_>,
    snapshot: &serde_json::value::RawValue,
    error_label: &str,
    max_attempts: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_delivery/queries/record_failure.sql",
        sqlx::types::Json(snapshot) as _,
        error_label,
        max_attempts
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn claim_retries(
    executor: impl sqlx::PgExecutor<'_>,
    batch_size: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_delivery/queries/claim_retries.sql",
        batch_size
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn claim_fresh(
    executor: impl sqlx::PgExecutor<'_>,
    batch_size: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log_delivery/queries/claim_fresh.sql", batch_size)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn park_undecodable(
    executor: impl sqlx::PgExecutor<'_>,
    delivery_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/spend_log_delivery/queries/park_undecodable.sql",
        delivery_ids
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn backlog(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log_delivery/queries/backlog.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn cleanup_applied(
    executor: impl sqlx::PgExecutor<'_>,
    retention_days: i32,
    batch_size: i32,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/spend_log_delivery/queries/cleanup_applied.sql",
        retention_days,
        batch_size
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn storage(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/spend_log_delivery/queries/storage.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn mark_applied(
    executor: impl sqlx::PgExecutor<'_>,
    delivery_ids: &[String],
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/spend_log_delivery/queries/mark_applied.sql",
        delivery_ids
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn limit_rollup_lock_wait(
    executor: impl sqlx::PgExecutor<'_>,
    timeout_ms: i32,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/spend_log_delivery/queries/limit_rollup_lock_wait.sql",
        timeout_ms
    )
    .fetch_all(executor)
    .await?)
}
