UPDATE "LiteLLM_SearchToolsTable"
SET "litellm_params" = $1::text::jsonb
WHERE "search_tool_id" = $2 AND "litellm_params" = $3::text::jsonb
