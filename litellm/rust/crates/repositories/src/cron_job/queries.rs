pub(super) async fn acquire_drain_lock(
    executor: impl sqlx::PgExecutor<'_>,
    holder: &str,
    expiry: f64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/cron_job/queries/acquire_drain_lock.sql",
        holder,
        expiry
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn release_drain_lock(
    executor: impl sqlx::PgExecutor<'_>,
    holder: &str,
    taken_at: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/cron_job/queries/release_drain_lock.sql",
        holder,
        taken_at
    )
    .execute(executor)
    .await?
    .rows_affected())
}
