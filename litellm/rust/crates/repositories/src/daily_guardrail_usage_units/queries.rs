pub(super) async fn daily_units(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    guardrail_ids: Option<&[String]>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_guardrail_usage_units/queries/daily_units.sql",
        start,
        end,
        guardrail_ids
    )
    .fetch_all(executor)
    .await?)
}
