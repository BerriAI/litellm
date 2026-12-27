UPDATE "LiteLLM_OrganizationTable" AS r
SET ("budget_id", "metadata", "models", "object_permission_id", "organization_alias", "spend", "updated_by", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
        CASE WHEN $2::jsonb ? 'metadata' THEN ($2::jsonb ->> 'metadata')::jsonb ELSE r."metadata" END,
        CASE WHEN $2::jsonb ? 'models' THEN v."models" ELSE r."models" END,
        CASE WHEN $2::jsonb ? 'object_permission_id' THEN v."object_permission_id" ELSE r."object_permission_id" END,
        CASE WHEN $2::jsonb ? 'organization_alias' THEN v."organization_alias" ELSE r."organization_alias" END,
        CASE WHEN $2::jsonb ? 'spend' THEN v."spend" ELSE r."spend" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_OrganizationTable", $2::jsonb) AS v
)
WHERE r."organization_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'metadata', r."metadata"::text,
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
