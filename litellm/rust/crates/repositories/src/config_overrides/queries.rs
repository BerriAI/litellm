pub(super) async fn record_by_config_type(
    executor: impl sqlx::PgExecutor<'_>,
    config_type: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/config_overrides/queries/record_by_config_type.sql",
        config_type
    )
    .fetch_optional(executor)
    .await?)
}
