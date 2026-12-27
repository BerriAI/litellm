pub(super) async fn records_by_credential_name(
    executor: impl sqlx::PgExecutor<'_>,
    credential_name: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user_provider_credentials/queries/records_by_credential_name.sql",
        credential_name
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/user_provider_credentials/queries/records_by_user_id.sql",
        user_id
    )
    .fetch_all(executor)
    .await?)
}
