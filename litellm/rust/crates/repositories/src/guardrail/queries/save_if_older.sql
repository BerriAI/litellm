UPDATE "LiteLLM_GuardrailsTable" AS r
SET ("guardrail_name", "activated_mounted_class", "litellm_params", "guardrail_info", "team_id", "updated_at", "status", "submitted_at", "reviewed_at") = (
    SELECT CASE WHEN $2::jsonb ? 'guardrail_name' THEN v."guardrail_name" ELSE r."guardrail_name" END,
        CASE WHEN $2::jsonb ? 'activated_mounted_class' THEN v."activated_mounted_class" ELSE r."activated_mounted_class" END,
        CASE WHEN $2::jsonb ? 'litellm_params' THEN ($2::jsonb ->> 'litellm_params')::jsonb ELSE r."litellm_params" END,
        CASE WHEN $2::jsonb ? 'guardrail_info' THEN ($2::jsonb ->> 'guardrail_info')::jsonb ELSE r."guardrail_info" END,
        CASE WHEN $2::jsonb ? 'team_id' THEN v."team_id" ELSE r."team_id" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $2::jsonb ? 'status' THEN v."status" ELSE r."status" END,
        CASE WHEN $2::jsonb ? 'submitted_at' THEN v."submitted_at" ELSE r."submitted_at" END,
        CASE WHEN $2::jsonb ? 'reviewed_at' THEN v."reviewed_at" ELSE r."reviewed_at" END
    FROM jsonb_populate_record(NULL::"LiteLLM_GuardrailsTable", $2::jsonb) AS v
)
WHERE r."guardrail_id" = $1
  AND r.updated_at < ($3::timestamptz AT TIME ZONE 'UTC')
RETURNING to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'guardrail_info', r."guardrail_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'submitted_at', to_char(r."submitted_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'reviewed_at', to_char(r."reviewed_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
