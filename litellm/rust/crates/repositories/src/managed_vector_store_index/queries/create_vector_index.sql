INSERT INTO "LiteLLM_ManagedVectorStoreIndexTable" AS r ("id", "index_name", "litellm_params", "index_info", "created_at", "created_by", "updated_at", "updated_by")
SELECT CASE WHEN $1::jsonb ? 'id' THEN v."id" ELSE gen_random_uuid()::text END,
        v."index_name",
        ($1::jsonb ->> 'litellm_params')::jsonb,
        ($1::jsonb ->> 'index_info')::jsonb,
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."created_by",
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."updated_by"
FROM jsonb_populate_record(NULL::"LiteLLM_ManagedVectorStoreIndexTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'index_info', r."index_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
