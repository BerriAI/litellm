pub(super) async fn health_history(
    executor: impl sqlx::PgExecutor<'_>,
    model_name: Option<&str>,
    status: Option<&str>,
    take: i64,
    skip: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/health_check/queries/health_history.sql",
        model_name,
        status,
        take,
        skip
    )
    .fetch_all(executor)
    .await?)
}
