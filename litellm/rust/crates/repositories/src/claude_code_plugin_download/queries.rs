pub(super) async fn count_records_by_plugin_id(
    executor: impl sqlx::PgExecutor<'_>,
    plugin_id: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/claude_code_plugin_download/queries/count_records_by_plugin_id.sql",
        plugin_id
    )
    .fetch_one(executor)
    .await?)
}
