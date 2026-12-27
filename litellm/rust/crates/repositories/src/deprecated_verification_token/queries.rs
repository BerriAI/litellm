pub(super) async fn record_by_token(
    executor: impl sqlx::PgExecutor<'_>,
    token: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/deprecated_verification_token/queries/record_by_token.sql",
        token
    )
    .fetch_optional(executor)
    .await?)
}
