WITH scoped AS NOT MATERIALIZED (
    SELECT r.*, end_user_id AS scope_entity
    FROM "LiteLLM_DailyEndUserSpend" r
    WHERE date >= $1::text AND date <= $2::text
      AND ($3::text[] IS NULL OR end_user_id = ANY($3))
      AND (end_user_id IS NULL OR end_user_id <> ALL($4::text[]))
      AND ($5::text[] IS NULL OR api_key = ANY($5))
      AND (($6::jsonb ->> 'model') IS NULL OR model = ($6 ->> 'model')
           OR (($6 ->> 'model') = ($6 ->> 'unknown_model') AND NULLIF(model, '') IS NULL))
)
, scoped_keys AS MATERIALIZED (
    SELECT DISTINCT api_key FROM scoped
), direct AS MATERIALIZED (
    SELECT s.api_key, k.token, k.team_id
    FROM scoped_keys s
    LEFT JOIN LATERAL (
        SELECT v.token, v.team_id FROM (
            SELECT token, team_id, 0 AS priority, NULL::timestamp AS deleted_at
            FROM "LiteLLM_VerificationToken"
            UNION ALL
            SELECT token, team_id, 1 AS priority, deleted_at
            FROM "LiteLLM_DeletedVerificationToken"
        ) v
        WHERE v.token = s.api_key ORDER BY priority, deleted_at DESC LIMIT 1
    ) k ON TRUE
), missing AS MATERIALIZED (
    SELECT api_key FROM direct WHERE token IS NULL AND api_key ~ '^[0-9a-f]{64}$'
), active_recovered AS MATERIALIZED (
    SELECT encode(sha256(convert_to(token, 'UTF8')), 'hex') AS digest, team_id
    FROM "LiteLLM_VerificationToken"
    WHERE EXISTS (SELECT 1 FROM missing)
      AND encode(sha256(convert_to(token, 'UTF8')), 'hex') = ANY(ARRAY(SELECT api_key FROM missing))
), still_missing AS MATERIALIZED (
    SELECT api_key FROM missing WHERE NOT EXISTS (
        SELECT 1 FROM active_recovered WHERE digest = missing.api_key
    )
), deleted_recovered AS MATERIALIZED (
    SELECT DISTINCT ON (token) encode(sha256(convert_to(token, 'UTF8')), 'hex') AS digest, team_id
    FROM "LiteLLM_DeletedVerificationToken"
    WHERE EXISTS (SELECT 1 FROM still_missing)
      AND encode(sha256(convert_to(token, 'UTF8')), 'hex') = ANY(ARRAY(SELECT api_key FROM still_missing))
    ORDER BY token, deleted_at DESC
), customer_keys AS MATERIALIZED (
    SELECT d.api_key, COALESCE(NULLIF(
        CASE WHEN d.token IS NOT NULL THEN d.team_id ELSE COALESCE(a.team_id, h.team_id) END,
        ''), 'Unassigned') AS team_id
    FROM direct d LEFT JOIN active_recovered a ON d.api_key = a.digest
    LEFT JOIN deleted_recovered h ON d.api_key = h.digest
), activity AS NOT MATERIALIZED (
    SELECT scoped.* FROM scoped
    WHERE ($6 -> 'team_ids') IS NULL OR api_key IN (
        SELECT api_key FROM customer_keys
        WHERE team_id IN (SELECT jsonb_array_elements_text($6 -> 'team_ids'))
    )
)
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
