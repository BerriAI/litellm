pub(super) async fn record_by_app_group_id(
    executor: impl sqlx::PgExecutor<'_>,
    app_group_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/app_group/queries/record_by_app_group_id.sql",
        app_group_id
    )
    .fetch_optional(executor)
    .await?)
}
