INSERT INTO "LiteLLM_ToolTable" AS t (
    tool_id, tool_name, origin, call_count, created_by, updated_by, key_hash, team_id, key_alias, user_agent,
    last_used_at, updated_at
)
SELECT tool_id, tool_name, origin, call_count, created_by, created_by, key_hash, team_id, key_alias, user_agent,
       NOW() AT TIME ZONE 'UTC', NOW() AT TIME ZONE 'UTC'
FROM jsonb_populate_recordset(NULL::"LiteLLM_ToolTable", $1)
ORDER BY tool_name
ON CONFLICT (tool_name) DO UPDATE SET
    call_count = t.call_count + EXCLUDED.call_count,
    last_used_at = EXCLUDED.last_used_at,
    updated_at = EXCLUDED.updated_at
