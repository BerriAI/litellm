INSERT INTO "LiteLLM_DailyGuardrailUsageUnits" (
    guardrail_id, date, team_id, api_key, usage_unit,
    units, cost, untracked_units, updated_at
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, CURRENT_TIMESTAMP AT TIME ZONE 'UTC')
ON CONFLICT (guardrail_id, date, team_id, api_key, usage_unit) DO UPDATE
SET units = "LiteLLM_DailyGuardrailUsageUnits".units + EXCLUDED.units,
    cost = "LiteLLM_DailyGuardrailUsageUnits".cost + EXCLUDED.cost,
    untracked_units = "LiteLLM_DailyGuardrailUsageUnits".untracked_units + EXCLUDED.untracked_units,
    updated_at = EXCLUDED.updated_at
