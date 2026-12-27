UPDATE "LiteLLM_ProjectTable" AS r
SET ("blocked", "budget_id", "description", "metadata", "model_rpm_limit", "model_tpm_limit", "models", "object_permission_id", "project_alias", "spend", "team_id", "updated_by", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'blocked' THEN v."blocked" ELSE r."blocked" END,
        CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
        CASE WHEN $2::jsonb ? 'description' THEN v."description" ELSE r."description" END,
        CASE WHEN $2::jsonb ? 'metadata' THEN ($2::jsonb ->> 'metadata')::jsonb ELSE r."metadata" END,
        CASE WHEN $2::jsonb ? 'model_rpm_limit' THEN ($2::jsonb ->> 'model_rpm_limit')::jsonb ELSE r."model_rpm_limit" END,
        CASE WHEN $2::jsonb ? 'model_tpm_limit' THEN ($2::jsonb ->> 'model_tpm_limit')::jsonb ELSE r."model_tpm_limit" END,
        CASE WHEN $2::jsonb ? 'models' THEN v."models" ELSE r."models" END,
        CASE WHEN $2::jsonb ? 'object_permission_id' THEN v."object_permission_id" ELSE r."object_permission_id" END,
        CASE WHEN $2::jsonb ? 'project_alias' THEN v."project_alias" ELSE r."project_alias" END,
        CASE WHEN $2::jsonb ? 'spend' THEN v."spend" ELSE r."spend" END,
        CASE WHEN $2::jsonb ? 'team_id' THEN v."team_id" ELSE r."team_id" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_ProjectTable", $2::jsonb) AS v
)
WHERE r."project_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'metadata', r."metadata"::text,
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'model_rpm_limit', r."model_rpm_limit"::text,
    'model_tpm_limit', r."model_tpm_limit"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
