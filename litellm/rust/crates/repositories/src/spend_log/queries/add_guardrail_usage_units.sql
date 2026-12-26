INSERT INTO "LiteLLM_DailyGuardrailUsageUnits" AS stored (
    guardrail_id, date, team_id, api_key, usage_unit, units, cost, untracked_units, created_at, updated_at
)
SELECT usage.*, NOW() AT TIME ZONE 'UTC', NOW() AT TIME ZONE 'UTC'
FROM jsonb_to_recordset($1::jsonb) AS usage(
    guardrail_id text, date text, team_id text, api_key text, usage_unit text,
    units bigint, cost float8, untracked_units bigint
)
ON CONFLICT (guardrail_id, date, team_id, api_key, usage_unit) DO UPDATE SET
    units = stored.units + EXCLUDED.units,
    cost = stored.cost + EXCLUDED.cost,
    untracked_units = stored.untracked_units + EXCLUDED.untracked_units,
    updated_at = NOW() AT TIME ZONE 'UTC'
