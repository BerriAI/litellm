UPDATE "LiteLLM_ProjectTable" AS r
SET ("budget_id", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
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
