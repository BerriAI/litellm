pub(super) async fn records_by_user_id_and_server_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_credentials/queries/records_by_user_id_and_server_id_in.sql",
        user_id,
        server_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_server_id(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_credentials/queries/records_by_server_id.sql",
        server_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_server_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    server_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_credentials/queries/records_by_server_id_in.sql",
        server_id_in
    )
    .fetch_all(executor)
    .await?)
}
