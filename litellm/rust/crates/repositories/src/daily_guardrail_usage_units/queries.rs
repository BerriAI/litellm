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

pub(super) async fn increment_usage(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::IncrementGuardrailUsageParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::IncrementGuardrailUsageParams {
        guardrail_id,
        date,
        team_id,
        api_key,
        usage_unit,
        units,
        cost,
        untracked_units,
    } = input;
    Ok(sqlx::query_file!(
        "src/daily_guardrail_usage_units/queries/increment_usage.sql",
        guardrail_id,
        date,
        team_id,
        api_key,
        usage_unit,
        units,
        cost,
        untracked_units
    )
    .execute(executor)
    .await?
    .rows_affected())
}
