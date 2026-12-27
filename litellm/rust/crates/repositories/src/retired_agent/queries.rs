pub(super) async fn record_by_original_agent_id(
    executor: impl sqlx::PgExecutor<'_>,
    original_agent_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/retired_agent/queries/record_by_original_agent_id.sql",
        original_agent_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn retire_agent(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<u64, litellm_db::Error> {
    Ok(
        sqlx::query_file!("src/retired_agent/queries/retire_agent.sql", agent_id)
            .execute(executor)
            .await?
            .rows_affected(),
    )
}
