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
SELECT (to_jsonb(activity) - 'scope_entity') || jsonb_build_object(
    'created_at', to_char(created_at, 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'),
    'updated_at', to_char(updated_at, 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')
) AS "row!: crate::RawJson"
FROM activity ORDER BY date DESC, id ASC
LIMIT $7 OFFSET $8
