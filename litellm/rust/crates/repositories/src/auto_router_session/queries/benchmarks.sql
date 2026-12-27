WITH result AS (
WITH
windowed AS (
    SELECT
    api_key, session_id, router_name, router_type, first_turn_at, last_turn_at,
    last_model, models, turns, unordered_turns, covered_turns, cache_hits,
    same_model_turns, same_model_hits, first_visit_turns, first_visit_hits,
    return_turns, return_hits, return_expired_misses, return_within_ttl_misses,
    ttl_5m_turns, ttl_1h_turns, total_tokens, spend, saved_spend, classifier_cost, classifier_cost_recorded_turns, tier_turns,
    baseline_models, savings_estimated_turns, savings_estimated_actual_spend, savings_estimated_saved_spend,
    savings_estimated_baseline_models
, NULL::text AS comparison_user_id FROM "LiteLLM_AutoRouterSession"
    WHERE $4::text IS NULL
      AND last_turn_at >= ($1::timestamptz AT TIME ZONE 'UTC')
      AND first_turn_at < ($2::timestamptz AT TIME ZONE 'UTC')
      AND ($3::text IS NULL OR api_key = $3::text)
    UNION ALL
    SELECT
    api_key, session_id, router_name, router_type, first_turn_at, last_turn_at,
    last_model, models, turns, unordered_turns, covered_turns, cache_hits,
    same_model_turns, same_model_hits, first_visit_turns, first_visit_hits,
    return_turns, return_hits, return_expired_misses, return_within_ttl_misses,
    ttl_5m_turns, ttl_1h_turns, total_tokens, spend, saved_spend, classifier_cost, classifier_cost_recorded_turns, tier_turns,
    baseline_models, savings_estimated_turns, savings_estimated_actual_spend, savings_estimated_saved_spend,
    savings_estimated_baseline_models
, user_id AS comparison_user_id FROM "LiteLLM_AutoRouterUserSession"
    WHERE (($4::text IS NOT NULL AND user_id = $4::text) OR ($4::text IS NULL AND api_key = ''))
      AND last_turn_at >= ($1::timestamptz AT TIME ZONE 'UTC')
      AND first_turn_at < ($2::timestamptz AT TIME ZONE 'UTC')
      AND ($3::text IS NULL OR api_key = $3::text)
)
,
tier_maps AS (
    SELECT router_name, router_type, jsonb_object_agg(tier, tier_turns) AS tier_turns
    FROM (
        SELECT router_name, router_type, kv.key AS tier, SUM((kv.value)::int)::int AS tier_turns
        FROM windowed, LATERAL jsonb_each_text(tier_turns) AS kv
        GROUP BY router_name, router_type, kv.key
    ) per_tier
    GROUP BY router_name, router_type
),
sessions AS (
    SELECT
        router_name,
        router_type,
        COUNT(*)::int AS sessions,
        SUM(turns)::int AS session_turns,
        SUM(unordered_turns)::int AS unordered_turns,
        SUM(covered_turns)::int AS covered_turns,
        SUM(cache_hits)::int AS cache_hits,
        SUM(same_model_turns)::int AS same_model_turns,
        SUM(same_model_hits)::int AS same_model_hits,
        SUM(first_visit_turns)::int AS first_visit_turns,
        SUM(first_visit_hits)::int AS first_visit_hits,
        SUM(return_turns)::int AS return_turns,
        SUM(return_hits)::int AS return_hits,
        SUM(return_expired_misses)::int AS return_expired_misses,
        SUM(return_within_ttl_misses)::int AS return_within_ttl_misses,
        SUM(ttl_5m_turns)::int AS ttl_5m_turns,
        SUM(ttl_1h_turns)::int AS ttl_1h_turns,
        SUM(total_tokens)::bigint AS total_tokens,
        SUM(EXTRACT(EPOCH FROM (last_turn_at - first_turn_at)))::float8 AS session_seconds
    FROM windowed
    GROUP BY router_name, router_type
),
days AS (
    SELECT
        router_name,
        router_type,
        SUM(turns)::int AS turns,
        CASE WHEN SUM(token_recorded_turns) = SUM(turns)
            THEN SUM(total_tokens)::bigint END AS day_total_tokens,
        SUM(spend)::float8 AS spend,
        SUM(saved_spend)::float8 AS saved_spend,
        SUM(savings_estimated_turns)::int AS savings_estimated_turns,
        SUM(savings_estimated_actual_spend)::float8 AS savings_estimated_actual_spend,
        SUM(savings_estimated_saved_spend)::float8 AS savings_estimated_saved_spend,
        SUM(classifier_cost)::float8 AS classifier_cost,
        SUM(classifier_cost_recorded_turns)::int AS classifier_cost_recorded_turns
    FROM "LiteLLM_AutoRouterDailySpend"
    WHERE date >= $5 AND date <= $6
      AND ($3::text IS NULL OR api_key = $3::text)
      AND ($4::text IS NULL OR user_id = $4::text)
    GROUP BY router_name, router_type
)
SELECT
    router_name,
    router_type,
    COALESCE(tier_maps.tier_turns, '{}'::jsonb) AS tier_turns,
    COALESCE(sessions.sessions, 0) AS sessions,
    COALESCE(sessions.session_turns, 0) AS session_turns,
    COALESCE(sessions.unordered_turns, 0) AS unordered_turns,
    COALESCE(sessions.covered_turns, 0) AS covered_turns,
    COALESCE(sessions.cache_hits, 0) AS cache_hits,
    COALESCE(sessions.same_model_turns, 0) AS same_model_turns,
    COALESCE(sessions.same_model_hits, 0) AS same_model_hits,
    COALESCE(sessions.first_visit_turns, 0) AS first_visit_turns,
    COALESCE(sessions.first_visit_hits, 0) AS first_visit_hits,
    COALESCE(sessions.return_turns, 0) AS return_turns,
    COALESCE(sessions.return_hits, 0) AS return_hits,
    COALESCE(sessions.return_expired_misses, 0) AS return_expired_misses,
    COALESCE(sessions.return_within_ttl_misses, 0) AS return_within_ttl_misses,
    COALESCE(sessions.ttl_5m_turns, 0) AS ttl_5m_turns,
    COALESCE(sessions.ttl_1h_turns, 0) AS ttl_1h_turns,
    COALESCE(sessions.total_tokens, 0) AS total_tokens,
    COALESCE(sessions.session_seconds, 0) AS session_seconds,
    COALESCE(days.turns, 0) AS turns,
    CASE WHEN days.turns IS NULL THEN 0 ELSE days.day_total_tokens END AS day_total_tokens,
    COALESCE(days.spend, 0) AS spend,
    COALESCE(days.saved_spend, 0) AS saved_spend,
    COALESCE(days.savings_estimated_turns, 0) AS savings_estimated_turns,
    COALESCE(days.savings_estimated_actual_spend, 0) AS savings_estimated_actual_spend,
    COALESCE(days.savings_estimated_saved_spend, 0) AS savings_estimated_saved_spend,
    COALESCE(days.classifier_cost, 0) AS classifier_cost,
    COALESCE(days.classifier_cost_recorded_turns, 0) AS classifier_cost_recorded_turns
FROM sessions
FULL OUTER JOIN days USING (router_name, router_type)
LEFT JOIN tier_maps USING (router_name, router_type)
ORDER BY spend DESC, router_name, router_type
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
