pub(super) async fn record_by_search_tool_id(
    executor: impl sqlx::PgExecutor<'_>,
    search_tool_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/search_tools/queries/record_by_search_tool_id.sql",
        search_tool_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/search_tools/queries/records_by_created_at_desc.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/search_tools/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}
