pub(super) async fn records_by_api_key_and_date(
    executor: impl sqlx::PgExecutor<'_>,
    api_key: &str,
    date: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_team_spend/queries/records_by_api_key_and_date.sql",
        api_key,
        date
    )
    .fetch_all(executor)
    .await?)
}
