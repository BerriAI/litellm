pub(super) async fn count_records_by_user_id(
    executor: impl sqlx::PgExecutor<'_>,
    user_id: &str,
) -> Result<i64, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/artifact/queries/count_records_by_user_id.sql", user_id)
            .fetch_one(executor)
            .await?,
    )
}
