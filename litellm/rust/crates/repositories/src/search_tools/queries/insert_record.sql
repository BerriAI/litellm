INSERT INTO "LiteLLM_SearchToolsTable" AS r ("search_tool_name", "litellm_params", "search_tool_info", "created_at", "updated_at", "search_tool_id")
VALUES ($1, $2, $3, ($4::timestamptz AT TIME ZONE 'UTC'), ($5::timestamptz AT TIME ZONE 'UTC'), gen_random_uuid()::text)
RETURNING to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'search_tool_info', r."search_tool_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
