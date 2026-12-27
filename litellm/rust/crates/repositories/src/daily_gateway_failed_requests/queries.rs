pub(super) async fn gateway_activity(
    executor: impl sqlx::PgExecutor<'_>,
    start_date: &str,
    end_date: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_gateway_failed_requests/queries/gateway_activity.sql",
        start_date,
        end_date
    )
    .fetch_all(executor)
    .await?)
}
