SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT r.date, r.model_group, r.model, r.custom_llm_provider, jsonb_build_object(
            'spend', SUM(r.spend),
            'prompt_tokens', SUM(r.prompt_tokens),
            'completion_tokens', SUM(r.completion_tokens),
            'request_count', SUM(r.request_count),
            'successful_requests', SUM(r.successful_requests),
            'failed_requests', SUM(r.failed_requests)
        ) AS "_sum"
    FROM "LiteLLM_DailyModelUsage" AS r
    JOIN jsonb_to_recordset($3::jsonb) AS picked(model_group text, model text, custom_llm_provider text)
        USING (model_group, model, custom_llm_provider)
    WHERE r.date BETWEEN $1 AND $2
    GROUP BY r.date, r.model_group, r.model, r.custom_llm_provider
    ORDER BY r.date
) AS result
