pub(super) async fn records_with_team(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/model/queries/records_with_team.sql")
            .fetch_all(executor)
            .await?,
    )
}
