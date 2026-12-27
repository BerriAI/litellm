UPDATE "LiteLLM_SearchToolsTable" AS r
SET "search_tool_name" = $2,
    "litellm_params" = $3,
    "search_tool_info" = $4,
    "updated_at" = ($5::timestamptz AT TIME ZONE 'UTC')
WHERE r."search_tool_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'search_tool_info', r."search_tool_info"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
