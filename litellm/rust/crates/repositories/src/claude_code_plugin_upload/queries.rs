pub(super) async fn upload_archive(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_name: &str,
    content: &[u8],
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/claude_code_plugin_upload/queries/upload_archive.sql",
        plugin_name,
        content
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn replace_archive(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_name: &str,
    content: &[u8],
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/claude_code_plugin_upload/queries/replace_archive.sql",
        plugin_name,
        content
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn record_by_plugin_name(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin_upload/queries/record_by_plugin_name.sql",
        plugin_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn remove_archive(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_name: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/claude_code_plugin_upload/queries/remove_archive.sql",
        plugin_name
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn active_archive(
    executor: impl sqlx::PgExecutor<'_>,
    name: &str,
    plugin_id: &str,
    manifest: Option<&str>,
    enabled: bool,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin_upload/queries/active_archive.sql",
        name,
        plugin_id,
        manifest,
        enabled
    )
    .fetch_optional(executor)
    .await?)
}
