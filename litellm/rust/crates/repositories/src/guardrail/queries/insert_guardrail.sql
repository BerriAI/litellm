INSERT INTO "LiteLLM_GuardrailsTable" AS r ("guardrail_id", "guardrail_name", "activated_mounted_class", "litellm_params", "guardrail_info", "team_id", "created_at", "updated_at", "status", "submitted_at", "reviewed_at")
SELECT CASE WHEN $1::jsonb ? 'guardrail_id' THEN v."guardrail_id" ELSE gen_random_uuid()::text END,
        v."guardrail_name",
        v."activated_mounted_class",
        ($1::jsonb ->> 'litellm_params')::jsonb,
        ($1::jsonb ->> 'guardrail_info')::jsonb,
        v."team_id",
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $1::jsonb ? 'status' THEN v."status" ELSE 'active' END,
        v."submitted_at",
        v."reviewed_at"
FROM jsonb_populate_record(NULL::"LiteLLM_GuardrailsTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'guardrail_info', r."guardrail_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'submitted_at', to_char(r."submitted_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'reviewed_at', to_char(r."reviewed_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
