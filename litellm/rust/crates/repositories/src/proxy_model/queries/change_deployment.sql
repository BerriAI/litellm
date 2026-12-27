UPDATE "LiteLLM_ProxyModelTable" AS r
SET ("model_name", "litellm_params", "updated_by", "blocked", "model_info", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'model_name' THEN v."model_name" ELSE r."model_name" END,
        CASE WHEN $2::jsonb ? 'litellm_params' THEN ($2::jsonb ->> 'litellm_params')::jsonb ELSE r."litellm_params" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        CASE WHEN $2::jsonb ? 'blocked' THEN v."blocked" ELSE r."blocked" END,
        CASE WHEN $2::jsonb ? 'model_info' THEN ($2::jsonb ->> 'model_info')::jsonb ELSE r."model_info" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at"
             ELSE date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC' END
    FROM jsonb_populate_record(NULL::"LiteLLM_ProxyModelTable", $2::jsonb) AS v
)
WHERE r."model_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'model_info', r."model_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
