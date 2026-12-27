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

pub(super) async fn daily_metrics(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    include_end: bool,
    guardrail_ids: Option<&[String]>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_guardrail_metrics/queries/daily_metrics.sql",
        start,
        end,
        include_end,
        guardrail_ids
    )
    .fetch_all(executor)
    .await?)
}
