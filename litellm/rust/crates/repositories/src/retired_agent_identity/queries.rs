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
