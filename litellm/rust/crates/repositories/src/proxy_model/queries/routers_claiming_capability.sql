SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    WITH normalized AS (
        SELECT CASE jsonb_typeof(litellm_params)
            WHEN 'string' THEN (litellm_params #>> '{}')::jsonb
            ELSE litellm_params
        END AS params
        FROM "LiteLLM_ProxyModelTable"
        WHERE model_id <> $1
    ), routers AS (
        SELECT params ->> 'model' AS model, params -> 'complexity_router_config' AS config
        FROM normalized
    ), classifiers AS (
        SELECT model, config, config ->> 'classifier_type' AS classifier,
               COALESCE(config -> 'opensource_classifier_config', config -> 'jev_classifier_config') AS oss
        FROM routers
    )
    SELECT model FROM classifiers
    WHERE CASE $2::text
        WHEN 'heuristic_v2' THEN classifier = 'heuristic_v2'
            OR (classifier IN ('heuristic_first', 'hybrid') AND config ->> 'local_heuristic' = 'heuristic_v2')
        WHEN 'capability' THEN classifier = 'capability'
        WHEN 'llm_v2' THEN classifier = 'llm_v2'
        WHEN 'tier_or_classifier_prompt' THEN
            jsonb_typeof(config -> 'tier_definitions') = 'array'
            OR (classifier = 'custom' AND jsonb_typeof(config -> 'tiers') = 'object'
                AND (config -> 'tiers') - $3::text[] <> '{}'::jsonb)
            OR (classifier = ANY($4::text[]) AND (
                config -> 'classifier_llm_config' ->> 'system_prompt' IS NOT NULL
                OR EXISTS (
                    SELECT 1 FROM unnest($5::text[]) AS prompt(field)
                    WHERE config ->> prompt.field IS NOT NULL
                )
            ))
            OR (classifier IN ('oss_classifier', 'jev')
                AND jsonb_typeof(oss -> 'instructions') = 'string'
                AND oss ->> 'instructions' <> $6)
    END
) AS result
