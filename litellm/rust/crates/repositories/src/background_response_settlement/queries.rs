pub(super) async fn claim_response(
    executor: impl sqlx::PgExecutor<'_>,
    response_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/background_response_settlement/queries/claim_response.sql",
        response_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn release_response(
    executor: impl sqlx::PgExecutor<'_>,
    response_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/background_response_settlement/queries/release_response.sql",
        response_id
    )
    .execute(executor)
    .await?
    .rows_affected())
}
