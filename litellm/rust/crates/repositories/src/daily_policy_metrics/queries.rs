pub(super) async fn daily_metrics(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    include_end: bool,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_policy_metrics/queries/daily_metrics.sql",
        start,
        end,
        include_end
    )
    .fetch_all(executor)
    .await?)
}
