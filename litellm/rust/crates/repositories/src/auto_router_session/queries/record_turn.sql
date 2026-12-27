WITH key_rollup AS (

INSERT INTO "LiteLLM_AutoRouterSession" AS t (

    api_key, session_id, router_name, router_type, first_turn_at, last_turn_at,
    last_model, models, turns, unordered_turns, covered_turns, cache_hits,
    same_model_turns, same_model_hits, first_visit_turns, first_visit_hits,
    return_turns, return_hits, return_expired_misses, return_within_ttl_misses,
    ttl_5m_turns, ttl_1h_turns, total_tokens, spend, saved_spend, classifier_cost, classifier_cost_recorded_turns, tier_turns,
    baseline_models, savings_estimated_turns, savings_estimated_actual_spend, savings_estimated_saved_spend,
    savings_estimated_baseline_models

)
SELECT
    $1, $2, $3::text, $4::text, $6::text::timestamp, $6::text::timestamp,
    $5::text, jsonb_build_object($5::text, jsonb_build_object('at', EXTRACT(EPOCH FROM $6::text::timestamp), 'ttl', $13::int)),
    1, 0, $11::int, $12::int,
    0, 0, 1, $12::int,
    0, 0, 0, 0,
    (CASE WHEN $13::int = 300 THEN 1 ELSE 0 END),
    (CASE WHEN $13::int = 3600 THEN 1 ELSE 0 END),
    $7::bigint, $8::float8, $9::float8,
    $10::float8, 1, (CASE WHEN $15::text IS NULL THEN '{}'::jsonb ELSE jsonb_build_object($15::text, 1) END), (CASE WHEN $16::text IS NULL THEN '{}'::jsonb ELSE jsonb_build_object($16::text, 1) END),
    $17::int, $18::float8,
    $19::float8, (CASE WHEN $17::int = 1 AND $16::text IS NOT NULL THEN jsonb_build_object($16::text, 1) ELSE '{}'::jsonb END)
WHERE $1::text <> '' AND $2::text <> ''
ON CONFLICT (api_key, session_id, router_name) DO UPDATE SET
    turns = t.turns + 1,
    total_tokens = t.total_tokens + EXCLUDED.total_tokens,
    spend = t.spend + EXCLUDED.spend,
    saved_spend = t.saved_spend + EXCLUDED.saved_spend,
    savings_estimated_turns = t.savings_estimated_turns + EXCLUDED.savings_estimated_turns,
    savings_estimated_actual_spend = t.savings_estimated_actual_spend + EXCLUDED.savings_estimated_actual_spend,
    savings_estimated_saved_spend = t.savings_estimated_saved_spend + EXCLUDED.savings_estimated_saved_spend,
    classifier_cost = t.classifier_cost + EXCLUDED.classifier_cost,
    classifier_cost_recorded_turns = t.classifier_cost_recorded_turns + 1,
    covered_turns = t.covered_turns + EXCLUDED.covered_turns,
    cache_hits = t.cache_hits + EXCLUDED.cache_hits,
    ttl_5m_turns = t.ttl_5m_turns + EXCLUDED.ttl_5m_turns,
    ttl_1h_turns = t.ttl_1h_turns + EXCLUDED.ttl_1h_turns,
    unordered_turns = t.unordered_turns + (CASE WHEN NOT ($6::text::timestamp >= t.last_turn_at) THEN 1 ELSE 0 END),
    same_model_turns = t.same_model_turns + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.last_model = $5::text THEN 1 ELSE 0 END),
    same_model_hits = t.same_model_hits + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.last_model = $5::text AND $12::int = 1 THEN 1 ELSE 0 END),
    first_visit_turns = t.first_visit_turns + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND NOT t.models ? $5::text THEN 1 ELSE 0 END),
    first_visit_hits = t.first_visit_hits + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND NOT t.models ? $5::text AND $12::int = 1 THEN 1 ELSE 0 END),
    return_turns = t.return_turns + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.models ? $5::text AND t.last_model <> $5::text THEN 1 ELSE 0 END),
    return_hits = t.return_hits + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.models ? $5::text AND t.last_model <> $5::text AND $12::int = 1 THEN 1 ELSE 0 END),
    return_expired_misses = t.return_expired_misses
        + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.models ? $5::text AND t.last_model <> $5::text AND $11::int = 1 AND $12::int = 0 AND (t.models -> $5::text ->> 'ttl') IS NOT NULL AND EXTRACT(EPOCH FROM $6::text::timestamp) - (t.models -> $5::text ->> 'at')::float8 > (t.models -> $5::text ->> 'ttl')::float8 THEN 1 ELSE 0 END),
    return_within_ttl_misses = t.return_within_ttl_misses
        + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.models ? $5::text AND t.last_model <> $5::text AND $11::int = 1 AND $12::int = 0 AND (t.models -> $5::text ->> 'ttl') IS NOT NULL AND EXTRACT(EPOCH FROM $6::text::timestamp) - (t.models -> $5::text ->> 'at')::float8 <= (t.models -> $5::text ->> 'ttl')::float8 THEN 1 ELSE 0 END),
    models = t.models || jsonb_build_object($5::text, jsonb_build_object(
        'at', (CASE WHEN $14::int = 1
               THEN GREATEST(COALESCE((t.models -> $5::text ->> 'at')::float8, 0), EXTRACT(EPOCH FROM $6::text::timestamp))
               ELSE COALESCE((t.models -> $5::text ->> 'at')::float8, EXTRACT(EPOCH FROM $6::text::timestamp)) END),
        'ttl', (CASE WHEN $6::text::timestamp >= t.last_turn_at
                THEN COALESCE($13::int, (t.models -> $5::text ->> 'ttl')::int)
                ELSE COALESCE((t.models -> $5::text ->> 'ttl')::int, $13::int) END)
    )),
    last_model = (CASE WHEN $6::text::timestamp >= t.last_turn_at THEN $5::text ELSE t.last_model END),
    tier_turns = (CASE WHEN $15::text IS NOT NULL AND t.router_type = $4::text
        THEN t.tier_turns || jsonb_build_object($15::text, COALESCE((t.tier_turns ->> $15::text)::int, 0) + 1)
        ELSE t.tier_turns END),
    baseline_models = (CASE WHEN $16::text IS NOT NULL
        THEN t.baseline_models || jsonb_build_object($16::text, COALESCE((t.baseline_models ->> $16::text)::int, 0) + 1)
        ELSE t.baseline_models END),
    savings_estimated_baseline_models = (CASE WHEN $17::int = 1 AND $16::text IS NOT NULL
        THEN t.savings_estimated_baseline_models || jsonb_build_object(
            $16::text, COALESCE((t.savings_estimated_baseline_models ->> $16::text)::int, 0) + 1)
        ELSE t.savings_estimated_baseline_models END),
    first_turn_at = LEAST(t.first_turn_at, EXCLUDED.first_turn_at),
    last_turn_at = GREATEST(t.last_turn_at, EXCLUDED.last_turn_at)

    RETURNING 1
),
day_rollup AS (
    INSERT INTO "LiteLLM_AutoRouterDailySpend" AS d (
        date, api_key, user_id, router_name, router_type, turns, total_tokens, token_recorded_turns,
        spend, saved_spend, savings_estimated_turns,
        savings_estimated_actual_spend, savings_estimated_saved_spend, classifier_cost, classifier_cost_recorded_turns
    )
    VALUES (
        ($6::text::timestamp)::date::text, $1::text, $20::text, $3::text,
        $4::text, 1, $7::bigint, $21::int,
        $8::float8, $9::float8, $17::int,
        $18::float8, $19::float8,
        $10::float8, 1
    )
    ON CONFLICT (date, api_key, user_id, router_name, router_type) DO UPDATE SET
        turns = d.turns + 1,
        total_tokens = d.total_tokens + EXCLUDED.total_tokens,
        token_recorded_turns = d.token_recorded_turns + EXCLUDED.token_recorded_turns,
        spend = d.spend + EXCLUDED.spend,
        saved_spend = d.saved_spend + EXCLUDED.saved_spend,
        savings_estimated_turns = d.savings_estimated_turns + EXCLUDED.savings_estimated_turns,
        savings_estimated_actual_spend = d.savings_estimated_actual_spend + EXCLUDED.savings_estimated_actual_spend,
        savings_estimated_saved_spend = d.savings_estimated_saved_spend + EXCLUDED.savings_estimated_saved_spend,
        classifier_cost = d.classifier_cost + EXCLUDED.classifier_cost,
        classifier_cost_recorded_turns = d.classifier_cost_recorded_turns + 1
    RETURNING 1
)


INSERT INTO "LiteLLM_AutoRouterUserSession" AS t (
    user_id,
    api_key, session_id, router_name, router_type, first_turn_at, last_turn_at,
    last_model, models, turns, unordered_turns, covered_turns, cache_hits,
    same_model_turns, same_model_hits, first_visit_turns, first_visit_hits,
    return_turns, return_hits, return_expired_misses, return_within_ttl_misses,
    ttl_5m_turns, ttl_1h_turns, total_tokens, spend, saved_spend, classifier_cost, classifier_cost_recorded_turns, tier_turns,
    baseline_models, savings_estimated_turns, savings_estimated_actual_spend, savings_estimated_saved_spend,
    savings_estimated_baseline_models

)
SELECT
    $20::text, $1, $2, $3::text, $4::text, $6::text::timestamp, $6::text::timestamp,
    $5::text, jsonb_build_object($5::text, jsonb_build_object('at', EXTRACT(EPOCH FROM $6::text::timestamp), 'ttl', $13::int)),
    1, 0, $11::int, $12::int,
    0, 0, 1, $12::int,
    0, 0, 0, 0,
    (CASE WHEN $13::int = 300 THEN 1 ELSE 0 END),
    (CASE WHEN $13::int = 3600 THEN 1 ELSE 0 END),
    $7::bigint, $8::float8, $9::float8,
    $10::float8, 1, (CASE WHEN $15::text IS NULL THEN '{}'::jsonb ELSE jsonb_build_object($15::text, 1) END), (CASE WHEN $16::text IS NULL THEN '{}'::jsonb ELSE jsonb_build_object($16::text, 1) END),
    $17::int, $18::float8,
    $19::float8, (CASE WHEN $17::int = 1 AND $16::text IS NOT NULL THEN jsonb_build_object($16::text, 1) ELSE '{}'::jsonb END)
WHERE $20::text <> '' AND $2::text <> ''
ON CONFLICT (user_id, api_key, session_id, router_name) DO UPDATE SET
    turns = t.turns + 1,
    total_tokens = t.total_tokens + EXCLUDED.total_tokens,
    spend = t.spend + EXCLUDED.spend,
    saved_spend = t.saved_spend + EXCLUDED.saved_spend,
    savings_estimated_turns = t.savings_estimated_turns + EXCLUDED.savings_estimated_turns,
    savings_estimated_actual_spend = t.savings_estimated_actual_spend + EXCLUDED.savings_estimated_actual_spend,
    savings_estimated_saved_spend = t.savings_estimated_saved_spend + EXCLUDED.savings_estimated_saved_spend,
    classifier_cost = t.classifier_cost + EXCLUDED.classifier_cost,
    classifier_cost_recorded_turns = t.classifier_cost_recorded_turns + 1,
    covered_turns = t.covered_turns + EXCLUDED.covered_turns,
    cache_hits = t.cache_hits + EXCLUDED.cache_hits,
    ttl_5m_turns = t.ttl_5m_turns + EXCLUDED.ttl_5m_turns,
    ttl_1h_turns = t.ttl_1h_turns + EXCLUDED.ttl_1h_turns,
    unordered_turns = t.unordered_turns + (CASE WHEN NOT ($6::text::timestamp >= t.last_turn_at) THEN 1 ELSE 0 END),
    same_model_turns = t.same_model_turns + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.last_model = $5::text THEN 1 ELSE 0 END),
    same_model_hits = t.same_model_hits + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.last_model = $5::text AND $12::int = 1 THEN 1 ELSE 0 END),
    first_visit_turns = t.first_visit_turns + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND NOT t.models ? $5::text THEN 1 ELSE 0 END),
    first_visit_hits = t.first_visit_hits + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND NOT t.models ? $5::text AND $12::int = 1 THEN 1 ELSE 0 END),
    return_turns = t.return_turns + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.models ? $5::text AND t.last_model <> $5::text THEN 1 ELSE 0 END),
    return_hits = t.return_hits + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.models ? $5::text AND t.last_model <> $5::text AND $12::int = 1 THEN 1 ELSE 0 END),
    return_expired_misses = t.return_expired_misses
        + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.models ? $5::text AND t.last_model <> $5::text AND $11::int = 1 AND $12::int = 0 AND (t.models -> $5::text ->> 'ttl') IS NOT NULL AND EXTRACT(EPOCH FROM $6::text::timestamp) - (t.models -> $5::text ->> 'at')::float8 > (t.models -> $5::text ->> 'ttl')::float8 THEN 1 ELSE 0 END),
    return_within_ttl_misses = t.return_within_ttl_misses
        + (CASE WHEN $6::text::timestamp >= t.last_turn_at AND t.models ? $5::text AND t.last_model <> $5::text AND $11::int = 1 AND $12::int = 0 AND (t.models -> $5::text ->> 'ttl') IS NOT NULL AND EXTRACT(EPOCH FROM $6::text::timestamp) - (t.models -> $5::text ->> 'at')::float8 <= (t.models -> $5::text ->> 'ttl')::float8 THEN 1 ELSE 0 END),
    models = t.models || jsonb_build_object($5::text, jsonb_build_object(
        'at', (CASE WHEN $14::int = 1
               THEN GREATEST(COALESCE((t.models -> $5::text ->> 'at')::float8, 0), EXTRACT(EPOCH FROM $6::text::timestamp))
               ELSE COALESCE((t.models -> $5::text ->> 'at')::float8, EXTRACT(EPOCH FROM $6::text::timestamp)) END),
        'ttl', (CASE WHEN $6::text::timestamp >= t.last_turn_at
                THEN COALESCE($13::int, (t.models -> $5::text ->> 'ttl')::int)
                ELSE COALESCE((t.models -> $5::text ->> 'ttl')::int, $13::int) END)
    )),
    last_model = (CASE WHEN $6::text::timestamp >= t.last_turn_at THEN $5::text ELSE t.last_model END),
    tier_turns = (CASE WHEN $15::text IS NOT NULL AND t.router_type = $4::text
        THEN t.tier_turns || jsonb_build_object($15::text, COALESCE((t.tier_turns ->> $15::text)::int, 0) + 1)
        ELSE t.tier_turns END),
    baseline_models = (CASE WHEN $16::text IS NOT NULL
        THEN t.baseline_models || jsonb_build_object($16::text, COALESCE((t.baseline_models ->> $16::text)::int, 0) + 1)
        ELSE t.baseline_models END),
    savings_estimated_baseline_models = (CASE WHEN $17::int = 1 AND $16::text IS NOT NULL
        THEN t.savings_estimated_baseline_models || jsonb_build_object(
            $16::text, COALESCE((t.savings_estimated_baseline_models ->> $16::text)::int, 0) + 1)
        ELSE t.savings_estimated_baseline_models END),
    first_turn_at = LEAST(t.first_turn_at, EXCLUDED.first_turn_at),
    last_turn_at = GREATEST(t.last_turn_at, EXCLUDED.last_turn_at)
