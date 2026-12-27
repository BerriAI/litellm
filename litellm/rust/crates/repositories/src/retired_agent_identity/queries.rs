pub(super) async fn record_by_provider_and_tenant_id_and_client_id(
    executor: impl sqlx::PgExecutor<'_>,
    provider: &str,
    tenant_id: &str,
    client_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/retired_agent_identity/queries/record_by_provider_and_tenant_id_and_client_id.sql",
        provider,
        tenant_id,
        client_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn remember_agent_identity(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<u64, litellm_db::Error> {
    Ok(sqlx::query_file!(
        "src/retired_agent_identity/queries/remember_agent_identity.sql",
        sqlx::types::Json(values) as _
    )
    .execute(executor)
    .await?
    .rows_affected())
}
