INSERT INTO "LiteLLM_ManagedVectorStoresTable" AS r ("vector_store_id", "custom_llm_provider", "vector_store_name", "vector_store_description", "vector_store_metadata", "created_at", "updated_at", "litellm_credential_name", "litellm_params", "team_id", "user_id")
SELECT v."vector_store_id",
        v."custom_llm_provider",
        v."vector_store_name",
        v."vector_store_description",
        ($1::jsonb ->> 'vector_store_metadata')::jsonb,
        CASE WHEN $1::jsonb ? 'created_at' THEN v."created_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $1::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        v."litellm_credential_name",
        ($1::jsonb ->> 'litellm_params')::jsonb,
        v."team_id",
        v."user_id"
FROM jsonb_populate_record(NULL::"LiteLLM_ManagedVectorStoresTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'vector_store_metadata', r."vector_store_metadata"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'litellm_params', r."litellm_params"::text
) AS "row!: crate::RawJson"
