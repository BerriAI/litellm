pub(super) async fn record_by_toolset_id(
    executor: impl sqlx::PgExecutor<'_>,
    toolset_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_toolset/queries/record_by_toolset_id.sql",
        toolset_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_toolset_name(
    executor: impl sqlx::PgExecutor<'_>,
    toolset_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_toolset/queries/first_record_by_toolset_name.sql",
        toolset_name
    )
    .fetch_optional(executor)
    .await?)
}
