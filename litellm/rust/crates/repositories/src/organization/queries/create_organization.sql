INSERT INTO "LiteLLM_OrganizationTable" AS r ("budget_id", "created_by", "metadata", "models", "object_permission_id", "organization_alias", "organization_id", "updated_by", "updated_at")
SELECT v."budget_id",
        v."created_by",
        CASE WHEN $1::jsonb ? 'metadata' THEN ($1::jsonb ->> 'metadata')::jsonb ELSE '{}'::jsonb END,
        v."models",
        v."object_permission_id",
        v."organization_alias",
        CASE WHEN $1::jsonb ? 'organization_id' THEN v."organization_id" ELSE gen_random_uuid()::text END,
        v."updated_by",
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_OrganizationTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'metadata', r."metadata"::text,
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
