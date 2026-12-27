pub(super) async fn first_record_by_token_by_deleted_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_verification_token/queries/first_record_by_token_by_deleted_at_desc.sql",
        token
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn first_record_by_key_id_by_deleted_at_asc(
    executor: impl sqlx::PgExecutor<'_>,
    key_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deleted_verification_token/queries/first_record_by_key_id_by_deleted_at_asc.sql",
        key_id
    )
    .fetch_optional(executor)
    .await?)
}
