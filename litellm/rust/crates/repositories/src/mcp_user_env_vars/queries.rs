pub(super) async fn record_by_user_id_and_server_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_env_vars/queries/record_by_user_id_and_server_id.sql",
        user_id,
        server_id
    )
    .fetch_optional(executor)
    .await?)
}
