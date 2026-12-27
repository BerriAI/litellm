WITH scoped AS NOT MATERIALIZED (
    SELECT r.*, CASE $6::jsonb ->> 'field' WHEN 'customer_member_id' THEN customer_member_id WHEN 'customer_team_id' THEN customer_team_id WHEN 'customer_org_id' THEN customer_org_id END AS scope_entity
    FROM "LiteLLM_DailyCustomerMemberSpend" r
    WHERE date >= $1::text AND date <= $2::text
      AND ($3::text[] IS NULL OR CASE $6::jsonb ->> 'field' WHEN 'customer_member_id' THEN customer_member_id WHEN 'customer_team_id' THEN customer_team_id WHEN 'customer_org_id' THEN customer_org_id END = ANY($3))
      AND (CASE $6::jsonb ->> 'field' WHEN 'customer_member_id' THEN customer_member_id WHEN 'customer_team_id' THEN customer_team_id WHEN 'customer_org_id' THEN customer_org_id END IS NULL OR CASE $6::jsonb ->> 'field' WHEN 'customer_member_id' THEN customer_member_id WHEN 'customer_team_id' THEN customer_team_id WHEN 'customer_org_id' THEN customer_org_id END <> ALL($4::text[]))
      AND ($5::text[] IS NULL OR api_key = ANY($5))
      AND (($6::jsonb ->> 'model') IS NULL OR model = ($6 ->> 'model')
           OR (($6 ->> 'model') = ($6 ->> 'unknown_model') AND NULLIF(model, '') IS NULL))
      AND (($6 ->> 'app') IS NULL OR app_id = ($6 ->> 'app'))
      AND (($6 ->> 'app_group') IS NULL OR app_group_id = ($6 ->> 'app_group'))
)
, activity AS NOT MATERIALIZED (SELECT * FROM scoped)
, top_keys AS (
    SELECT api_key, COUNT(*) OVER () AS distinct_api_keys
    FROM activity WHERE api_key <> ($6 ->> 'sentinel')
    GROUP BY api_key ORDER BY SUM(spend::numeric) DESC, CASE WHEN api_key = '' THEN ($6 ->> 'unattributed')
                                                        WHEN api_key = ($6 ->> 'unattributed') OR api_key LIKE 'raw:%' THEN 'raw:' || api_key ELSE api_key END
    LIMIT $7
), page AS NOT MATERIALIZED (
    SELECT *, COALESCE(NULLIF(model, ''), $6 ->> 'unknown_model') AS normalized_model,
           COALESCE(NULLIF(model_group, ''), NULLIF(model, ''), $6 ->> 'unknown_group') AS normalized_group
    FROM activity
    WHERE ($8::text IS NULL OR date >= $8) AND ($9::text IS NULL OR date <= $9)
)
, entity_keys AS (
    SELECT COALESCE(scope_entity, '') AS entity_id, COUNT(DISTINCT api_key)::bigint AS distinct_api_keys
    FROM activity WHERE api_key <> ($6 ->> 'sentinel')
    GROUP BY COALESCE(scope_entity, '')
), rollups AS (
    SELECT e.*, COALESCE(k.distinct_api_keys, 0)::bigint AS distinct_api_keys
    FROM (
        SELECT COALESCE(scope_entity, '') AS entity_id, date, NULL::text AS api_key, 1 AS api_key_rolled,
               SUM(spend)::float AS spend,
               0::float AS ptu_flat_cost,
               SUM(prompt_tokens)::bigint AS prompt_tokens,
               SUM(completion_tokens)::bigint AS completion_tokens,
               SUM(cache_read_input_tokens)::bigint AS cache_read_input_tokens,
               SUM(cache_creation_input_tokens)::bigint AS cache_creation_input_tokens,
               SUM(cache_cost)::float AS cache_cost,
               SUM(priced_cache_tokens)::bigint AS priced_cache_tokens,
               SUM(compression_saved_tokens)::bigint AS compression_saved_tokens,
               SUM(compression_savings_spend)::float AS compression_savings_spend,
               SUM(prompt_caching_savings_spend)::float AS prompt_caching_savings_spend,
               SUM(gateway_injected_caching_savings_spend)::float AS gateway_injected_caching_savings_spend,
               SUM(autorouter_savings_spend)::float AS autorouter_savings_spend,
               SUM(guardrail_spend)::float AS guardrail_spend,
               SUM(customer_margin_spend)::float AS customer_margin_spend,
               SUM(api_requests)::bigint AS api_requests,
               SUM(successful_requests)::bigint AS successful_requests,
               SUM(failed_requests)::bigint AS failed_requests,
               SUM(total_response_time_ms)::bigint AS total_response_time_ms,
               SUM(timed_requests)::bigint AS timed_requests
        FROM page GROUP BY date, COALESCE(scope_entity, '')
    ) e LEFT JOIN entity_keys k ON k.entity_id = e.entity_id
    UNION ALL
    SELECT COALESCE(scope_entity, '') AS entity_id, date, api_key, 0 AS api_key_rolled,
           SUM(spend)::float AS spend,
               0::float AS ptu_flat_cost,
               SUM(prompt_tokens)::bigint AS prompt_tokens,
               SUM(completion_tokens)::bigint AS completion_tokens,
               SUM(cache_read_input_tokens)::bigint AS cache_read_input_tokens,
               SUM(cache_creation_input_tokens)::bigint AS cache_creation_input_tokens,
               SUM(cache_cost)::float AS cache_cost,
               SUM(priced_cache_tokens)::bigint AS priced_cache_tokens,
               SUM(compression_saved_tokens)::bigint AS compression_saved_tokens,
               SUM(compression_savings_spend)::float AS compression_savings_spend,
               SUM(prompt_caching_savings_spend)::float AS prompt_caching_savings_spend,
               SUM(gateway_injected_caching_savings_spend)::float AS gateway_injected_caching_savings_spend,
               SUM(autorouter_savings_spend)::float AS autorouter_savings_spend,
               SUM(guardrail_spend)::float AS guardrail_spend,
               SUM(customer_margin_spend)::float AS customer_margin_spend,
               SUM(api_requests)::bigint AS api_requests,
               SUM(successful_requests)::bigint AS successful_requests,
               SUM(failed_requests)::bigint AS failed_requests,
               SUM(total_response_time_ms)::bigint AS total_response_time_ms,
               SUM(timed_requests)::bigint AS timed_requests,
           NULL::bigint AS distinct_api_keys
    FROM page JOIN top_keys USING (api_key)
    GROUP BY date, COALESCE(scope_entity, ''), api_key
)
SELECT date AS "day?", api_key AS "api_key?", entity_id AS "entity_id?",
       row_to_json(r) AS "payload!: crate::RawJson"
FROM rollups r ORDER BY date DESC NULLS FIRST
