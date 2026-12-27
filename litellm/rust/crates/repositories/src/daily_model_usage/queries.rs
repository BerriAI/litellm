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
