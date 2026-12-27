WITH scoped AS NOT MATERIALIZED (
    SELECT r.*, organization_id AS scope_entity
    FROM "LiteLLM_DailyOrganizationSpend" r
    WHERE date >= $1::text AND date <= $2::text
      AND ($3::text[] IS NULL OR organization_id = ANY($3))
      AND (organization_id IS NULL OR organization_id <> ALL($4::text[]))
      AND ($5::text[] IS NULL OR api_key = ANY($5))
      AND (($6::jsonb ->> 'model') IS NULL OR model = ($6 ->> 'model')
           OR (($6 ->> 'model') = ($6 ->> 'unknown_model') AND NULLIF(model, '') IS NULL))
)
, activity AS NOT MATERIALIZED (SELECT * FROM scoped)
, rollups AS (
    SELECT g.date, g.guardrail_id, COALESCE(t.guardrail_name, g.guardrail_id) AS guardrail_name, g.api_key,
           COALESCE(SUM(g.cost), 0)::float AS spend,
           COALESCE(SUM(CASE WHEN g.cost IS NULL THEN g.units ELSE g.untracked_units END), 0)::bigint AS untracked_units
    FROM "LiteLLM_DailyGuardrailUsageUnits" g
    LEFT JOIN "LiteLLM_GuardrailsTable" t ON t.guardrail_id = g.guardrail_id
    WHERE g.date >= $1 AND g.date <= $2
      AND EXISTS (SELECT 1 FROM activity a WHERE a.date = g.date AND a.api_key = g.api_key)
    GROUP BY g.date, g.guardrail_id, t.guardrail_name, g.api_key
)
SELECT date AS "day?", api_key AS "api_key?", NULL::text AS "entity_id?",
       row_to_json(r) AS "payload!: crate::RawJson"
FROM rollups r ORDER BY date DESC NULLS FIRST
