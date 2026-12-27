pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/tool/queries/records.sql")
        .fetch_all(executor)
        .await?)
}

pub(super) async fn record_by_tool_name(
    executor: impl sqlx::PgExecutor<'_>,
    tool_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/tool/queries/record_by_tool_name.sql", tool_name)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_tool_name_in(
    executor: impl sqlx::PgExecutor<'_>,
    tool_name_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/tool/queries/records_by_tool_name_in.sql", tool_name_in)
            .fetch_all(executor)
            .await?,
    )
}
