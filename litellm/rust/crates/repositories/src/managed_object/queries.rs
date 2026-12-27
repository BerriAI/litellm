pub(super) async fn first_record_by_file_purpose_and_batch_processed(
    executor: impl sqlx::PgExecutor<'_>,
    file_purpose: &str,
    batch_processed: bool,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/first_record_by_file_purpose_and_batch_processed.sql",
        file_purpose,
        batch_processed
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_model_object_id_and_file_purpose(
    executor: impl sqlx::PgExecutor<'_>,
    model_object_id: &str,
    file_purpose: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/first_record_by_model_object_id_and_file_purpose.sql",
        model_object_id,
        file_purpose
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_unified_object_id_and_file_purpose(
    executor: impl sqlx::PgExecutor<'_>,
    unified_object_id: &str,
    file_purpose: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/first_record_by_unified_object_id_and_file_purpose.sql",
        unified_object_id,
        file_purpose
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_status_in_and_file_purpose_by_created_at_asc_take(
    executor: impl sqlx::PgExecutor<'_>,
    status_in: &[String],
    file_purpose: &str,
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/managed_object/queries/records_by_status_in_and_file_purpose_by_created_at_asc_take.sql", status_in, file_purpose, take).fetch_all(executor).await?)
}

pub(super) async fn records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take(
    executor: impl sqlx::PgExecutor<'_>,
    file_purpose: &str,
    batch_processed: bool,
    status_not_in: &[String],
    take: i64,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/managed_object/queries/records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take.sql", file_purpose, batch_processed, status_not_in, take).fetch_all(executor).await?)
}

pub(super) async fn first_record_by_unified_object_id(
    executor: impl sqlx::PgExecutor<'_>,
    unified_object_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/first_record_by_unified_object_id.sql",
        unified_object_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_file_purpose_and_created_by_in(
    executor: impl sqlx::PgExecutor<'_>,
    file_purpose: &str,
    created_by_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/records_by_file_purpose_and_created_by_in.sql",
        file_purpose,
        created_by_in
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_model_object_id(
    executor: impl sqlx::PgExecutor<'_>,
    model_object_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/record_by_model_object_id.sql",
        model_object_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_model_object_id(
    executor: impl sqlx::PgExecutor<'_>,
    model_object_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/managed_object/queries/first_record_by_model_object_id.sql",
        model_object_id
    )
    .fetch_optional(executor)
    .await?)
}
