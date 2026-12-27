UPDATE "LiteLLM_TeamTable" AS r
SET ("team_alias", "organization_id", "object_permission_id", "admins", "members", "members_with_roles", "metadata", "max_budget", "soft_budget", "spend", "models", "max_parallel_requests", "tpm_limit", "rpm_limit", "tpd_limit", "budget_duration", "budget_reset_at", "blocked", "created_at", "updated_at", "model_spend", "model_max_budget", "router_settings", "team_member_permissions", "access_group_ids", "policies", "default_team_member_models", "budget_limits", "model_id", "allow_team_guardrail_config") = (
    SELECT CASE WHEN $2::jsonb ? 'team_alias' THEN v."team_alias" ELSE r."team_alias" END,
        CASE WHEN $2::jsonb ? 'organization_id' THEN v."organization_id" ELSE r."organization_id" END,
        CASE WHEN $2::jsonb ? 'object_permission_id' THEN v."object_permission_id" ELSE r."object_permission_id" END,
        CASE WHEN $2::jsonb ? 'admins' THEN v."admins" ELSE r."admins" END,
        CASE WHEN $2::jsonb ? 'members' THEN v."members" ELSE r."members" END,
        CASE WHEN $2::jsonb ? 'members_with_roles' THEN ($2::jsonb ->> 'members_with_roles')::jsonb ELSE r."members_with_roles" END,
        CASE WHEN $2::jsonb ? 'metadata' THEN ($2::jsonb ->> 'metadata')::jsonb ELSE r."metadata" END,
        CASE WHEN $2::jsonb ? 'max_budget' THEN v."max_budget" ELSE r."max_budget" END,
        CASE WHEN $2::jsonb ? 'soft_budget' THEN v."soft_budget" ELSE r."soft_budget" END,
        CASE WHEN $2::jsonb ? 'spend' THEN v."spend" ELSE r."spend" END,
        CASE WHEN $2::jsonb ? 'models' THEN v."models" ELSE r."models" END,
        CASE WHEN $2::jsonb ? 'max_parallel_requests' THEN v."max_parallel_requests" ELSE r."max_parallel_requests" END,
        CASE WHEN $2::jsonb ? 'tpm_limit' THEN v."tpm_limit" ELSE r."tpm_limit" END,
        CASE WHEN $2::jsonb ? 'rpm_limit' THEN v."rpm_limit" ELSE r."rpm_limit" END,
        CASE WHEN $2::jsonb ? 'tpd_limit' THEN v."tpd_limit" ELSE r."tpd_limit" END,
        CASE WHEN $2::jsonb ? 'budget_duration' THEN v."budget_duration" ELSE r."budget_duration" END,
        CASE WHEN $2::jsonb ? 'budget_reset_at' THEN v."budget_reset_at" ELSE r."budget_reset_at" END,
        CASE WHEN $2::jsonb ? 'blocked' THEN v."blocked" ELSE r."blocked" END,
        CASE WHEN $2::jsonb ? 'created_at' THEN v."created_at" ELSE r."created_at" END,
        CASE WHEN $2::jsonb ? 'updated_at' THEN v."updated_at" ELSE (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC') END,
        CASE WHEN $2::jsonb ? 'model_spend' THEN ($2::jsonb ->> 'model_spend')::jsonb ELSE r."model_spend" END,
        CASE WHEN $2::jsonb ? 'model_max_budget' THEN ($2::jsonb ->> 'model_max_budget')::jsonb ELSE r."model_max_budget" END,
        CASE WHEN $2::jsonb ? 'router_settings' THEN ($2::jsonb ->> 'router_settings')::jsonb ELSE r."router_settings" END,
        CASE WHEN $2::jsonb ? 'team_member_permissions' THEN v."team_member_permissions" ELSE r."team_member_permissions" END,
        CASE WHEN $2::jsonb ? 'access_group_ids' THEN v."access_group_ids" ELSE r."access_group_ids" END,
        CASE WHEN $2::jsonb ? 'policies' THEN v."policies" ELSE r."policies" END,
        CASE WHEN $2::jsonb ? 'default_team_member_models' THEN v."default_team_member_models" ELSE r."default_team_member_models" END,
        CASE WHEN $2::jsonb ? 'budget_limits' THEN ($2::jsonb ->> 'budget_limits')::jsonb ELSE r."budget_limits" END,
        CASE WHEN $2::jsonb ? 'model_id' THEN v."model_id" ELSE r."model_id" END,
        CASE WHEN $2::jsonb ? 'allow_team_guardrail_config' THEN v."allow_team_guardrail_config" ELSE r."allow_team_guardrail_config" END
    FROM jsonb_populate_record(NULL::"LiteLLM_TeamTable", $2::jsonb) AS v
)
WHERE r."team_id" = $1
  AND (NOT $3 OR (r."max_budget" IS NOT DISTINCT FROM $4::float8
                  AND r."organization_id" IS NOT DISTINCT FROM $5::text))
RETURNING to_jsonb(r) || jsonb_build_object(
    'admins', COALESCE(to_jsonb(r."admins"), '[]'::jsonb),
    'members', COALESCE(to_jsonb(r."members"), '[]'::jsonb),
    'members_with_roles', r."members_with_roles"::text,
    'metadata', r."metadata"::text,
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'budget_reset_at', to_char(r."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'model_spend', r."model_spend"::text,
    'model_max_budget', r."model_max_budget"::text,
    'router_settings', r."router_settings"::text,
    'team_member_permissions', COALESCE(to_jsonb(r."team_member_permissions"), '[]'::jsonb),
    'access_group_ids', COALESCE(to_jsonb(r."access_group_ids"), '[]'::jsonb),
    'policies', COALESCE(to_jsonb(r."policies"), '[]'::jsonb),
    'default_team_member_models', COALESCE(to_jsonb(r."default_team_member_models"), '[]'::jsonb),
    'budget_limits', r."budget_limits"::text,
    'litellm_model_table', (
        SELECT (to_jsonb(j0) - 'aliases') || jsonb_build_object(
            'model_aliases', j0."aliases"::text,
            'created_at', to_char(j0."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
            'updated_at', to_char(j0."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )
        FROM "LiteLLM_ModelTable" AS j0
        WHERE j0."id" = r."model_id"
    ),
    'object_permission', (
        SELECT jsonb_build_object(
            'object_permission_id', j1."object_permission_id",
            'mcp_servers', COALESCE(to_jsonb(j1."mcp_servers"), '[]'::jsonb),
            'mcp_access_groups', COALESCE(to_jsonb(j1."mcp_access_groups"), '[]'::jsonb),
            'mcp_tool_permissions', j1."mcp_tool_permissions"::text,
            'vector_stores', COALESCE(to_jsonb(j1."vector_stores"), '[]'::jsonb),
            'agents', COALESCE(to_jsonb(j1."agents"), '[]'::jsonb),
            'agent_access_groups', COALESCE(to_jsonb(j1."agent_access_groups"), '[]'::jsonb),
            'models', COALESCE(to_jsonb(j1."models"), '[]'::jsonb),
            'blocked_tools', COALESCE(to_jsonb(j1."blocked_tools"), '[]'::jsonb),
            'mcp_toolsets', COALESCE(to_jsonb(j1."mcp_toolsets"), '[]'::jsonb),
            'search_tools', COALESCE(to_jsonb(j1."search_tools"), '[]'::jsonb),
            'mcp_tool_search_enabled', j1."mcp_tool_search_enabled",
            'mcp_tool_search_ranking', j1."mcp_tool_search_ranking",
            'mcp_tool_search_embedding_model', j1."mcp_tool_search_embedding_model",
            'skills', COALESCE(to_jsonb(j1."skills"), '[]'::jsonb),
            'apps', COALESCE(to_jsonb(j1."apps"), '[]'::jsonb)
        )
        FROM "LiteLLM_ObjectPermissionTable" AS j1
        WHERE j1."object_permission_id" = r."object_permission_id"
    )
) AS "row!: crate::RawJson"
