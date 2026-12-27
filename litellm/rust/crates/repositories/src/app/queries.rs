pub(super) async fn record_by_app_id(
    executor: impl sqlx::PgExecutor<'_>,
    app_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/app/queries/record_by_app_id.sql", app_id)
            .fetch_optional(executor)
            .await?,
    )
}
