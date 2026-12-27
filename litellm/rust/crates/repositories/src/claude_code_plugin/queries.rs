pub(super) async fn record_by_name(
    executor: impl sqlx::PgExecutor<'_>,
    name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/claude_code_plugin/queries/record_by_name.sql", name)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_enabled(
    executor: impl sqlx::PgExecutor<'_>,
    enabled: bool,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin/queries/records_by_enabled.sql",
        enabled
    )
    .fetch_all(executor)
    .await?)
}
