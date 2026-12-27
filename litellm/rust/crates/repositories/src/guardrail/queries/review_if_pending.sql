UPDATE "LiteLLM_GuardrailsTable" AS r
SET ("status", "reviewed_at", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'status' THEN v."status" ELSE r."status" END,
        CASE WHEN $2::jsonb ? 'reviewed_at' THEN v."reviewed_at" ELSE r."reviewed_at" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
    FROM jsonb_populate_record(NULL::"LiteLLM_GuardrailsTable", $2::jsonb) AS v
)
WHERE r."guardrail_id" = $1
  AND r.status = 'pending_review' AND r.updated_at = ($3::timestamptz AT TIME ZONE 'UTC')
RETURNING to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'guardrail_info', r."guardrail_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'submitted_at', to_char(r."submitted_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'reviewed_at', to_char(r."reviewed_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
