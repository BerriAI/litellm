pub(super) async fn first_record_by_guardrail_id(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_guardrail_metrics/queries/first_record_by_guardrail_id.sql",
        guardrail_id
    )
    .fetch_optional(executor)
    .await?)
}
