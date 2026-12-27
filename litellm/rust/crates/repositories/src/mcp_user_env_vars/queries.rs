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

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/mcp_user_env_vars/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records_by_user_id_and_server_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/mcp_user_env_vars/queries/records_by_user_id_and_server_id_in.sql",
        user_id,
        server_id_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn remove_server_rows(
    executor: impl sqlx::PgExecutor<'_>,
    server_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_user_env_vars/queries/remove_server_rows.sql",
        server_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn remove_env_vars(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_user_env_vars/queries/remove_env_vars.sql",
        user_id,
        server_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn merge_env_vars(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id: &str,
    contents: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_user_env_vars/queries/merge_env_vars.sql",
        user_id,
        server_id,
        contents
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn rotate_env_vars(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
    server_id: &str,
    contents: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/mcp_user_env_vars/queries/rotate_env_vars.sql",
        user_id,
        server_id,
        contents
    )
    .execute(executor)
    .await?
    .rows_affected())
}
