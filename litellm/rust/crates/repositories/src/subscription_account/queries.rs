pub(super) async fn records_by_created_at_asc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/subscription_account/queries/records_by_created_at_asc.sql")
            .fetch_all(executor)
            .await?,
    )
}
