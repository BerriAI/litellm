INSERT INTO "LiteLLM_DailyModelUsage" (
    date, model_group, model, custom_llm_provider, task_type,
    spend, prompt_tokens, completion_tokens, request_count, successful_requests, failed_requests, total_response_time_ms, timed_requests, updated_at
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, CURRENT_TIMESTAMP AT TIME ZONE 'UTC')
ON CONFLICT (date, model_group, model, custom_llm_provider, task_type) DO UPDATE
SET spend = "LiteLLM_DailyModelUsage".spend + EXCLUDED.spend,
    prompt_tokens = "LiteLLM_DailyModelUsage".prompt_tokens + EXCLUDED.prompt_tokens,
    completion_tokens = "LiteLLM_DailyModelUsage".completion_tokens + EXCLUDED.completion_tokens,
    request_count = "LiteLLM_DailyModelUsage".request_count + EXCLUDED.request_count,
    successful_requests = "LiteLLM_DailyModelUsage".successful_requests + EXCLUDED.successful_requests,
    failed_requests = "LiteLLM_DailyModelUsage".failed_requests + EXCLUDED.failed_requests,
    total_response_time_ms = "LiteLLM_DailyModelUsage".total_response_time_ms + EXCLUDED.total_response_time_ms,
    timed_requests = "LiteLLM_DailyModelUsage".timed_requests + EXCLUDED.timed_requests,
    updated_at = EXCLUDED.updated_at
