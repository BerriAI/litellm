pub(super) async fn records_with_object_permission_and_identity_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent/queries/records_with_object_permission_and_identity_by_created_at_desc.sql"
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn record_by_agent_id_with_identity(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent/queries/record_by_agent_id_with_identity.sql",
        agent_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_created_by(
    executor: impl sqlx::PgExecutor<'_>,
    created_by: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/records_by_created_by.sql", created_by)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn record_by_agent_id_with_object_permission_and_identity(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/agent/queries/record_by_agent_id_with_object_permission_and_identity.sql",
        agent_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_agent_id(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/record_by_agent_id.sql", agent_id)
            .fetch_optional(executor)
            .await?,
    )
}

pub(super) async fn records_by_agent_id_in(
    executor: impl sqlx::PgExecutor<'_>,
    agent_id_in: &[String],
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/agent/queries/records_by_agent_id_in.sql", agent_id_in)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!("src/agent/queries/records.sql")
        .fetch_all(executor)
        .await?)
}
