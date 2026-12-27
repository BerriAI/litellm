SELECT to_jsonb(r) || jsonb_build_object(
    'first_turn_at', to_char(r."first_turn_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'last_turn_at', to_char(r."last_turn_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'models', r."models"::text,
    'savings_estimated_baseline_models', r."savings_estimated_baseline_models"::text,
    'tier_turns', r."tier_turns"::text,
    'baseline_models', r."baseline_models"::text
) AS "row!: crate::RawJson"
FROM "LiteLLM_AutoRouterSession" AS r
WHERE r."api_key" = $1
  AND r."session_id" = $2
ORDER BY r."last_turn_at" DESC
LIMIT 1
