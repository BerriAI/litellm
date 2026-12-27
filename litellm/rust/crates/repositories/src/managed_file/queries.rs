pub(super) async fn first_record_by_unified_file_id(
    executor: impl sqlx::PgExecutor<'_>,
    unified_file_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/first_record_by_unified_file_id.sql",
        unified_file_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_flat_model_file_ids_has(
    executor: impl sqlx::PgExecutor<'_>,
    flat_model_file_ids_has: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/first_record_by_flat_model_file_ids_has.sql",
        flat_model_file_ids_has
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_flat_model_file_ids_has(
    executor: impl sqlx::PgExecutor<'_>,
    flat_model_file_ids_has: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/records_by_flat_model_file_ids_has.sql",
        flat_model_file_ids_has
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_flat_model_file_ids_has_by_created_at_asc(
    executor: impl sqlx::PgExecutor<'_>,
    flat_model_file_ids_has: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_file/queries/records_by_flat_model_file_ids_has_by_created_at_asc.sql",
        flat_model_file_ids_has
    )
    .fetch_all(executor)
    .await?)
}
