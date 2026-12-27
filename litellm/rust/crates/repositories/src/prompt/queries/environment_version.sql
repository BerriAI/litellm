SELECT to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'prompt_info', r."prompt_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_PromptTable" AS r
WHERE r."prompt_id" = $1 AND r."environment" = $2 AND ($3::int IS NULL OR r."version" = $3)
ORDER BY r."version" DESC LIMIT 1
