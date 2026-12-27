SELECT (to_jsonb(r) - 'version') || jsonb_build_object(
    'litellm_params', r."litellm_params"::text,
    'agent_card_params', r."agent_card_params"::text,
    'static_headers', r."static_headers"::text,
    'extra_headers', COALESCE(to_jsonb(r."extra_headers"), '[]'::jsonb),
    'kill_switch', r."kill_switch"::text,
    'agent_access_groups', COALESCE(to_jsonb(r."agent_access_groups"), '[]'::jsonb),
    'access_group_ids', COALESCE(to_jsonb(r."access_group_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'object_permission', (
        SELECT jsonb_build_object(
            'object_permission_id', j0."object_permission_id",
            'mcp_servers', COALESCE(to_jsonb(j0."mcp_servers"), '[]'::jsonb),
            'mcp_access_groups', COALESCE(to_jsonb(j0."mcp_access_groups"), '[]'::jsonb),
            'mcp_tool_permissions', j0."mcp_tool_permissions"::text,
            'vector_stores', COALESCE(to_jsonb(j0."vector_stores"), '[]'::jsonb),
            'agents', COALESCE(to_jsonb(j0."agents"), '[]'::jsonb),
            'agent_access_groups', COALESCE(to_jsonb(j0."agent_access_groups"), '[]'::jsonb),
            'models', COALESCE(to_jsonb(j0."models"), '[]'::jsonb),
            'blocked_tools', COALESCE(to_jsonb(j0."blocked_tools"), '[]'::jsonb),
            'mcp_toolsets', COALESCE(to_jsonb(j0."mcp_toolsets"), '[]'::jsonb),
            'search_tools', COALESCE(to_jsonb(j0."search_tools"), '[]'::jsonb),
            'mcp_tool_search_enabled', j0."mcp_tool_search_enabled",
            'mcp_tool_search_ranking', j0."mcp_tool_search_ranking",
            'mcp_tool_search_embedding_model', j0."mcp_tool_search_embedding_model",
            'skills', COALESCE(to_jsonb(j0."skills"), '[]'::jsonb),
            'apps', COALESCE(to_jsonb(j0."apps"), '[]'::jsonb)
        )
        FROM "LiteLLM_ObjectPermissionTable" AS j0
        WHERE j0."object_permission_id" = r."object_permission_id"
    ),
    'identity', (
        SELECT to_jsonb(j1) || jsonb_build_object(
            'required_roles', COALESCE(to_jsonb(j1."required_roles"), '[]'::jsonb),
            'required_scopes', COALESCE(to_jsonb(j1."required_scopes"), '[]'::jsonb),
            'last_authenticated_at', to_char(j1."last_authenticated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )
        FROM "LiteLLM_AgentIdentity" AS j1
        WHERE j1."agent_id" = r."agent_id"
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_AgentsTable" AS r
ORDER BY r."created_at" DESC
