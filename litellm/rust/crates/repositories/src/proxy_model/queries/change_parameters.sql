UPDATE "LiteLLM_ProxyModelTable" AS r
SET ("litellm_params", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'litellm_params' THEN ($2::jsonb ->> 'litellm_params')::jsonb ELSE r."litellm_params" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_ProxyModelTable", $2::jsonb) AS v
)
WHERE r."model_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'model_info', r."model_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
