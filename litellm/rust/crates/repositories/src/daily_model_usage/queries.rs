pub(super) async fn increment_usage(
    executor: impl sqlx::PgExecutor<'_>,
    input: super::IncrementModelUsageParams<'_>,
) -> Result<u64, litellm_db::Error> {
    let super::IncrementModelUsageParams {
        date,
        model_group,
        model,
        custom_llm_provider,
        task_type,
        spend,
        prompt_tokens,
        completion_tokens,
        request_count,
        successful_requests,
        failed_requests,
        total_response_time_ms,
        timed_requests,
    } = input;
    Ok(sqlx::query_file!(
        "src/daily_model_usage/queries/increment_usage.sql",
        date,
        model_group,
        model,
        custom_llm_provider,
        task_type,
        spend,
        prompt_tokens,
        completion_tokens,
        request_count,
        successful_requests,
        failed_requests,
        total_response_time_ms,
        timed_requests
    )
    .execute(executor)
    .await?
    .rows_affected())
}

pub(super) async fn task_usage(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/daily_model_usage/queries/task_usage.sql", start, end)
            .fetch_all(executor)
            .await?,
    )
}

pub(super) async fn deployment_usage(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_model_usage/queries/deployment_usage.sql",
        start,
        end
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn selected_daily_usage(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
    selected: &serde_json::value::RawValue,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(sqlx::query_file_scalar!(
        "src/daily_model_usage/queries/selected_daily_usage.sql",
        start,
        end,
        sqlx::types::Json(selected) as _
    )
    .fetch_all(executor)
    .await?)
}

pub(super) async fn daily_totals(
    executor: impl sqlx::PgExecutor<'_>,
    start: &str,
    end: &str,
) -> Result<Vec<crate::RawJson>, litellm_db::Error> {
    Ok(
        sqlx::query_file_scalar!("src/daily_model_usage/queries/daily_totals.sql", start, end)
            .fetch_all(executor)
            .await?,
    )
}
