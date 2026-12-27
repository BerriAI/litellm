pub(super) async fn record_by_guardrail_id(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/record_by_guardrail_id.sql",
        guardrail_id
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn record_by_guardrail_name(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_name: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/record_by_guardrail_name.sql",
        guardrail_name
    )
    .fetch_optional(executor)
    .await?)
}

pub(super) async fn records_by_status_by_created_at_desc(
    executor: impl sqlx::PgExecutor<'_>,
    status: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/guardrail/queries/records_by_status_by_created_at_desc.sql",
        status
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn records(
    executor: impl sqlx::PgExecutor<'_>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/guardrail/queries/records.sql")
            .fetch_all(executor)
            .await?,
    )
}
