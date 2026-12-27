UPDATE "LiteLLM_SearchToolsTable"
SET litellm_params = $3::text::jsonb, updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
WHERE search_tool_id = $1 AND litellm_params = $2::text::jsonb
