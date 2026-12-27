UPDATE "LiteLLM_MCPServerTable" AS r
SET "issuer" = $2,
    "updated_by" = $3,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."server_id" = $1
RETURNING (to_jsonb(r) - 'additional_auth') || jsonb_build_object(
    'credentials', r."credentials"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'mcp_info', r."mcp_info"::text,
    'mcp_access_groups', COALESCE(to_jsonb(r."mcp_access_groups"), '[]'::jsonb),
    'allowed_tools', COALESCE(to_jsonb(r."allowed_tools"), '[]'::jsonb),
    'tool_name_to_display_name', r."tool_name_to_display_name"::text,
    'tool_name_to_description', r."tool_name_to_description"::text,
    'pinned_tools', r."pinned_tools"::text,
    'extra_headers', COALESCE(to_jsonb(r."extra_headers"), '[]'::jsonb),
    'static_headers', r."static_headers"::text,
    'env_vars', r."env_vars"::text,
    'last_health_check', to_char(r."last_health_check", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'args', COALESCE(to_jsonb(r."args"), '[]'::jsonb),
    'env', r."env"::text,
    'oauth_identity_binding', r."oauth_identity_binding"::text,
    'byok_description', COALESCE(to_jsonb(r."byok_description"), '[]'::jsonb),
    'events', r."events"::text,
    'submitted_at', to_char(r."submitted_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'reviewed_at', to_char(r."reviewed_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
