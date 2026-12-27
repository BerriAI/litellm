pub(super) async fn record_by_id(
    executor: impl sqlx::PgExecutor<'_>,
    id_value: i64,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/alert/queries/record_by_id.sql", id_value)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn record_by_detection_key(
    executor: impl sqlx::PgExecutor<'_>,
    detection_key: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/alert/queries/record_by_detection_key.sql",
        detection_key
    )
    .fetch_optional(executor)
    .await?)
}
