SELECT jsonb_build_object('search_tool_id', "search_tool_id", 'litellm_params', "litellm_params") AS "row!: crate::RawJson"
FROM "LiteLLM_SearchToolsTable"
WHERE "litellm_params" IS NOT NULL
