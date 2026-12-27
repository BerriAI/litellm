pub(super) async fn record_by_issuer_and_tenant_id_and_oid(
    executor: impl sqlx::PgExecutor<'_>,
    issuer: &str,
    tenant_id: &str,
    oid: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/verified_subject/queries/record_by_issuer_and_tenant_id_and_oid.sql",
        issuer,
        tenant_id,
        oid
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn enroll_interactive_human(
    executor: impl sqlx::PgExecutor<'_>,
    values: &serde_json::value::RawValue,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/verified_subject/queries/enroll_interactive_human.sql",
        sqlx::types::Json(values) as _
    )
    .fetch_optional(executor)
    .await?)
}
