UPDATE "LiteLLM_AccessGroupTable" AS r
SET ("access_group_name", "description", "access_model_names", "access_mcp_server_ids", "mcp_tool_permissions", "access_agent_ids", "access_skill_names", "access_vector_store_ids", "assigned_team_ids", "assigned_key_ids", "updated_at", "updated_by") = (
    SELECT CASE WHEN $2::jsonb ? 'access_group_name' THEN v."access_group_name" ELSE r."access_group_name" END,
        CASE WHEN $2::jsonb ? 'description' THEN v."description" ELSE r."description" END,
        CASE WHEN $2::jsonb ? 'access_model_names' THEN v."access_model_names" ELSE r."access_model_names" END,
        CASE WHEN $2::jsonb ? 'access_mcp_server_ids' THEN v."access_mcp_server_ids" ELSE r."access_mcp_server_ids" END,
        CASE WHEN $2::jsonb ? 'mcp_tool_permissions' THEN ($2::jsonb ->> 'mcp_tool_permissions')::jsonb ELSE r."mcp_tool_permissions" END,
        CASE WHEN $2::jsonb ? 'access_agent_ids' THEN v."access_agent_ids" ELSE r."access_agent_ids" END,
        CASE WHEN $2::jsonb ? 'access_skill_names' THEN v."access_skill_names" ELSE r."access_skill_names" END,
        CASE WHEN $2::jsonb ? 'access_vector_store_ids' THEN v."access_vector_store_ids" ELSE r."access_vector_store_ids" END,
        CASE WHEN $2::jsonb ? 'assigned_team_ids' THEN v."assigned_team_ids" ELSE r."assigned_team_ids" END,
        CASE WHEN $2::jsonb ? 'assigned_key_ids' THEN v."assigned_key_ids" ELSE r."assigned_key_ids" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END
    FROM jsonb_populate_record(NULL::"LiteLLM_AccessGroupTable", $2::jsonb) AS v
)
WHERE r."access_group_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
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
