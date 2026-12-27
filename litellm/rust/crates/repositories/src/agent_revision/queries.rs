pub(super) async fn open_team_agent_ids(
    executor: impl sqlx::PgExecutor<'_>,
    agent_ids: &[String],
    team_ids: &[String],
    user_id: Option<&str>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent_revision/queries/open_team_agent_ids.sql",
        agent_ids,
        team_ids,
        user_id
    )
    .fetch_all(executor)
    .await?)
}
