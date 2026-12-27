pub(super) async fn record_by_server_id(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_server_oauth_client/queries/record_by_server_id.sql",
        server_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_server_oauth_client/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}
