INSERT INTO "LiteLLM_PromptTable" AS r ("id", "prompt_id", "version", "environment", "created_by", "litellm_params", "prompt_info", "created_at", "updated_at")
SELECT CASE WHEN $1::jsonb ? 'id' THEN v."id" ELSE gen_random_uuid()::text END,
        v."prompt_id",
        CASE WHEN $1::jsonb ? 'version' THEN v."version" ELSE 1 END,
        CASE WHEN $1::jsonb ? 'environment' THEN v."environment" ELSE 'development' END,
        v."created_by",
        ($1::jsonb ->> 'litellm_params')::jsonb,
        ($1::jsonb ->> 'prompt_info')::jsonb,
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END
FROM jsonb_populate_record(NULL::"LiteLLM_PromptTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'prompt_info', r."prompt_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
