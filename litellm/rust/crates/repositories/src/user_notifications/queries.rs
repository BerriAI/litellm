pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/user_notifications/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}
