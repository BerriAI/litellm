INSERT INTO "LiteLLM_ProjectTable" AS r ("project_id", "project_alias", "description", "team_id", "budget_id", "metadata", "models", "spend", "model_spend", "model_rpm_limit", "model_tpm_limit", "blocked", "object_permission_id", "created_at", "created_by", "updated_at", "updated_by")
SELECT CASE WHEN $1::jsonb ? 'project_id' THEN v."project_id" ELSE gen_random_uuid()::text END,
        v."project_alias",
        v."description",
        v."team_id",
        v."budget_id",
        CASE WHEN $1::jsonb ? 'metadata' THEN ($1::jsonb ->> 'metadata')::jsonb ELSE '{}'::jsonb END,
        v."models",
        CASE WHEN $1::jsonb ? 'spend' THEN v."spend" ELSE 0.0 END,
        CASE WHEN $1::jsonb ? 'model_spend' THEN ($1::jsonb ->> 'model_spend')::jsonb ELSE '{}'::jsonb END,
        CASE WHEN $1::jsonb ? 'model_rpm_limit' THEN ($1::jsonb ->> 'model_rpm_limit')::jsonb ELSE '{}'::jsonb END,
        CASE WHEN $1::jsonb ? 'model_tpm_limit' THEN ($1::jsonb ->> 'model_tpm_limit')::jsonb ELSE '{}'::jsonb END,
        CASE WHEN $1::jsonb ? 'blocked' THEN v."blocked" ELSE false END,
        v."object_permission_id",
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."created_by",
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."updated_by"
FROM jsonb_populate_record(NULL::"LiteLLM_ProjectTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'metadata', r."metadata"::text,
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'model_rpm_limit', r."model_rpm_limit"::text,
    'model_tpm_limit', r."model_tpm_limit"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'litellm_budget_table', (
        SELECT to_jsonb(j0) || jsonb_build_object(
            'model_max_budget', j0."model_max_budget"::text,
            'model_tpm_limit', j0."model_tpm_limit"::text,
            'model_rpm_limit', j0."model_rpm_limit"::text,
            'budget_limits', j0."budget_limits"::text,
            'budget_reset_at', to_char(j0."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'allowed_models', COALESCE(to_jsonb(j0."allowed_models"), '[]'::jsonb),
            'temp_budget_expiry', to_char(j0."temp_budget_expiry", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'created_at', to_char(j0."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j0."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )
        FROM "LiteLLM_BudgetTable" AS j0
        WHERE j0."budget_id" = r."budget_id"
    )
) AS "row!: crate::RawJson"
