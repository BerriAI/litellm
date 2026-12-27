SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT r.task_type, r.model_group, r.model, r.custom_llm_provider, jsonb_build_object(
            'spend', SUM(r.spend),
            'prompt_tokens', SUM(r.prompt_tokens),
            'completion_tokens', SUM(r.completion_tokens),
            'request_count', SUM(r.request_count),
            'successful_requests', SUM(r.successful_requests),
            'failed_requests', SUM(r.failed_requests)
        ) AS "_sum"
    FROM "LiteLLM_DailyModelUsage" AS r
    WHERE r.date BETWEEN $1 AND $2
    GROUP BY r.task_type, r.model_group, r.model, r.custom_llm_provider
) AS result
