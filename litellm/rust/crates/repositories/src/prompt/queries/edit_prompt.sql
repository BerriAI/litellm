UPDATE "LiteLLM_PromptTable" AS r
SET ("litellm_params", "prompt_info", "created_by", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'litellm_params' THEN ($2::jsonb ->> 'litellm_params')::jsonb ELSE r."litellm_params" END,
        CASE WHEN $2::jsonb ? 'prompt_info' THEN ($2::jsonb ->> 'prompt_info')::jsonb ELSE r."prompt_info" END,
        CASE WHEN $2::jsonb ? 'created_by' THEN v."created_by" ELSE r."created_by" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_PromptTable", $2::jsonb) AS v
)
WHERE r."id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'prompt_info', r."prompt_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
