SELECT to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'index_info', r."index_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ManagedVectorStoreIndexTable" AS r
ORDER BY r."created_at" DESC
