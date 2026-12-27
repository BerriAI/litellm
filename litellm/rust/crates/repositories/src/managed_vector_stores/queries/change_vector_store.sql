UPDATE "LiteLLM_ManagedVectorStoresTable" AS r
SET ("custom_llm_provider", "vector_store_name", "vector_store_description", "vector_store_metadata", "updated_at", "litellm_credential_name", "litellm_params", "team_id", "user_id") = (
    SELECT CASE WHEN $2::jsonb ? 'custom_llm_provider' THEN v."custom_llm_provider" ELSE r."custom_llm_provider" END,
        CASE WHEN $2::jsonb ? 'vector_store_name' THEN v."vector_store_name" ELSE r."vector_store_name" END,
        CASE WHEN $2::jsonb ? 'vector_store_description' THEN v."vector_store_description" ELSE r."vector_store_description" END,
        CASE WHEN $2::jsonb ? 'vector_store_metadata' THEN ($2::jsonb ->> 'vector_store_metadata')::jsonb ELSE r."vector_store_metadata" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $2::jsonb ? 'litellm_credential_name' THEN v."litellm_credential_name" ELSE r."litellm_credential_name" END,
        CASE WHEN $2::jsonb ? 'litellm_params' THEN ($2::jsonb ->> 'litellm_params')::jsonb ELSE r."litellm_params" END,
        CASE WHEN $2::jsonb ? 'team_id' THEN v."team_id" ELSE r."team_id" END,
        CASE WHEN $2::jsonb ? 'user_id' THEN v."user_id" ELSE r."user_id" END
    FROM jsonb_populate_record(NULL::"LiteLLM_ManagedVectorStoresTable", $2::jsonb) AS v
)
WHERE r."vector_store_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'vector_store_metadata', r."vector_store_metadata"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'litellm_params', r."litellm_params"::text
) AS "row!: crate::RawJson"
