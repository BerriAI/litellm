INSERT INTO "LiteLLM_ProxyModelTable" AS r ("model_name", "litellm_params", "created_by", "updated_by", "blocked", "model_id", "model_info", "updated_at")
SELECT v."model_name",
        ($1::jsonb ->> 'litellm_params')::jsonb,
        v."created_by",
        v."updated_by",
        CASE WHEN $1::jsonb ? 'blocked' THEN v."blocked" ELSE false END,
        CASE WHEN $1::jsonb ? 'model_id' THEN v."model_id" ELSE gen_random_uuid()::text END,
        ($1::jsonb ->> 'model_info')::jsonb,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_ProxyModelTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'model_info', r."model_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
