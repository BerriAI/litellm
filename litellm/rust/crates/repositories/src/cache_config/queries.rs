pub(super) async fn record_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/cache_config/queries/record_by_id.sql", id_value)
            .fetch_optional(executor)
            .await?,
    )
}
