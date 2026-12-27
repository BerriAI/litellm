pub(super) async fn records_by_vector_store_id_in_take(
    executor: impl sqlx::PgExecutor<'_>,
    vector_store_id_in: &[String],
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_stores/queries/records_by_vector_store_id_in_take.sql",
        vector_store_id_in,
        take
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_vector_store_id(
    executor: impl sqlx::PgExecutor<'_>,
    vector_store_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_stores/queries/record_by_vector_store_id.sql",
        vector_store_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_vector_store_name_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    vector_store_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_vector_stores/queries/records_by_vector_store_name_by_created_at_desc.sql",
        vector_store_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!(
            "src/managed_vector_stores/queries/records_by_created_at_desc.sql"
        )
        .fetch_all(executor)
        .await?,
    )
}
