SELECT to_jsonb(r) || jsonb_build_object(
    'access_model_names', COALESCE(to_jsonb(r."access_model_names"), '[]'::jsonb),
    'access_mcp_server_ids', COALESCE(to_jsonb(r."access_mcp_server_ids"), '[]'::jsonb),
    'mcp_tool_permissions', r."mcp_tool_permissions"::text,
    'access_agent_ids', COALESCE(to_jsonb(r."access_agent_ids"), '[]'::jsonb),
    'access_skill_names', COALESCE(to_jsonb(r."access_skill_names"), '[]'::jsonb),
    'access_vector_store_ids', COALESCE(to_jsonb(r."access_vector_store_ids"), '[]'::jsonb),
    'assigned_team_ids', COALESCE(to_jsonb(r."assigned_team_ids"), '[]'::jsonb),
    'assigned_key_ids', COALESCE(to_jsonb(r."assigned_key_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_AccessGroupTable" AS r
WHERE r."access_group_id" = ANY($1::text[])
