pub(super) async fn record_by_index_name(
    executor: impl sqlx::PgExecutor<'_>,
    index_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_store_index/queries/record_by_index_name.sql",
        index_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_store_index/queries/records_by_created_at_desc.sql"
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/managed_vector_store_index/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}
