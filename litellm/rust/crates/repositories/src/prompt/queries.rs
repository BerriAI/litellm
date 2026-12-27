pub(super) async fn records_by_prompt_id_and_environment(
    executor: impl sqlx::PgExecutor<'_>,
    prompt_id: &str,
    environment: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/prompt/queries/records_by_prompt_id_and_environment.sql",
        prompt_id,
        environment
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records_by_prompt_id(
    executor: impl sqlx::PgExecutor<'_>,
    prompt_id: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/prompt/queries/records_by_prompt_id.sql", prompt_id)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/prompt/queries/records.sql")
        .fetch_all(executor)
        .await?)
}
