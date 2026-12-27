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

pub(super) async fn first_counts(
    executor: impl sqlx::PgExecutor<'_>,
    guardrail_id: &str,
) -> Result<Option<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_guardrail_metrics/queries/first_counts.sql",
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

pub(super) async fn daily_counts(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    include_end: bool,
    guardrail_ids: Option<&[String]>,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_guardrail_metrics/queries/daily_counts.sql",
        start,
        end,
        include_end,
        guardrail_ids
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn add_counts(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::AddCountsParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::AddCountsParams {
        guardrail_id,
        date,
        requests_evaluated,
        passed_count,
        blocked_count,
        flagged_count,
    } = input;
    Ok(sqlx::query_file!(
        "src/daily_guardrail_metrics/queries/add_counts.sql",
        guardrail_id,
        date,
        requests_evaluated,
        passed_count,
        blocked_count,
        flagged_count
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn add_timed_counts(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::AddTimedCountsParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::AddTimedCountsParams {
        guardrail_id,
        date,
        requests_evaluated,
        passed_count,
        blocked_count,
        flagged_count,
        total_latency_ms,
        latency_count,
    } = input;
    Ok(sqlx::query_file!(
        "src/daily_guardrail_metrics/queries/add_timed_counts.sql",
        guardrail_id,
        date,
        requests_evaluated,
        passed_count,
        blocked_count,
        flagged_count,
        total_latency_ms,
        latency_count
    )
    .execute(executor)
    .await?
    .rows_affected())
}
