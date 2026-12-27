pub(super) async fn snapshot_plugin(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
    content: Option<&[u8]>,
) -> Result<(), litellm_db::Error> {
    sqlx::query_file!(
        "src/claude_code_plugin_version/queries/snapshot_plugin.sql",
        sqlx::types::Json(values) as _,
        content
    )
    .execute(executor)
    .await?;
    Ok(())
}

pub(super) async fn published_snapshot_count(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_id: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin_version/queries/published_snapshot_count.sql",
        plugin_id
    )
    .fetch_one(executor)
    .await?)
}

pub(super) async fn published_version(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_id: &str,
    enabled: bool,
    version_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin_version/queries/published_version.sql",
        plugin_id,
        enabled,
        version_id
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn published_versions(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_id: &str,
    enabled: bool,
    page_size: i64,
    page_offset: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin_version/queries/published_versions.sql",
        plugin_id,
        enabled,
        page_size,
        page_offset
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn archive_version(
    executor: impl sqlx::PgExecutor<'_>,
    version_id: &str,
    plugin_id: &str,
    enabled: bool,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin_version/queries/archive_version.sql",
        version_id,
        plugin_id,
        enabled
    )
    .fetch_optional(executor)
    .await?)
}
