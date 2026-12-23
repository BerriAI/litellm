SELECT
  (
    SELECT to_jsonb(u) || jsonb_build_object(
      'teams', COALESCE(to_jsonb(u.teams), '[]'::jsonb),
      'models', COALESCE(to_jsonb(u.models), '[]'::jsonb),
      'allowed_cache_controls', COALESCE(to_jsonb(u.allowed_cache_controls), '[]'::jsonb),
      'policies', COALESCE(to_jsonb(u.policies), '[]'::jsonb),
      'last_breach_check_at', to_char(u.last_breach_check_at, utc.format),
      'budget_reset_at', to_char(CASE WHEN limits.applied THEN a.budget_reset_at ELSE u.budget_reset_at END, utc.format),
      'spend', u.spend + COALESCE(a.spend, 0),
      'max_budget', CASE WHEN limits.applied THEN b.max_budget ELSE u.max_budget END,
      'rollover_max_budget', CASE WHEN limits.applied THEN b.rollover_max_budget ELSE u.rollover_max_budget END,
      'rollover_credit', CASE WHEN limits.applied THEN a.rollover_credit ELSE u.rollover_credit END,
      'max_parallel_requests', CASE WHEN limits.applied THEN b.max_parallel_requests ELSE u.max_parallel_requests END,
      'tpm_limit', CASE WHEN limits.applied THEN b.tpm_limit ELSE u.tpm_limit END,
      'rpm_limit', CASE WHEN limits.applied THEN b.rpm_limit ELSE u.rpm_limit END,
      'budget_duration', CASE WHEN limits.applied THEN b.budget_duration ELSE u.budget_duration END,
      'model_max_budget', CASE WHEN limits.applied THEN COALESCE(b.model_max_budget, '{}') ELSE u.model_max_budget END,
      'created_at', to_char(u.created_at, utc.format),
      'updated_at', to_char(u.updated_at, utc.format),
      'organization_memberships', COALESCE((
        SELECT jsonb_agg(to_jsonb(om) || jsonb_build_object(
          'spend', om.spend + COALESCE((
           SELECT a.spend FROM "LiteLLM_AppliedBudget" AS a
           WHERE a.id = 'legacy-link:organization_member:' || length(om.user_id) || ':' || om.user_id || ':' || om.organization_id
       ), 0),
          'created_at', to_char(om.created_at, utc.format),
          'updated_at', to_char(om.updated_at, utc.format)
        ))
        FROM "LiteLLM_OrganizationMembership" om WHERE om.user_id = u.user_id
      ), '[]'::jsonb)
    )
    FROM "LiteLLM_UserTable" u
    CROSS JOIN LATERAL (
      SELECT COALESCE(
        (SELECT mode || ':' || phase FROM "LiteLLM_AppliedBudgetMigration" WHERE id = 'applied_budgets'),
        'off:done'
      ) AS at
    ) AS state
    LEFT JOIN "LiteLLM_AppliedBudget" AS a
      ON state.at IN ('on:moving_spend', 'on:done', 'rolled_back:copying_back')
      AND a.entity_type = 'user'
      AND a.entity_id = u.user_id
      AND a.budget_id = 'applied-own:user:' || u.user_id
    LEFT JOIN "LiteLLM_BudgetTable" AS b ON b.budget_id = a.budget_id
    CROSS JOIN LATERAL (
      SELECT (state.at IN ('on:moving_spend', 'on:done') AND a.id IS NOT NULL)
        OR COALESCE(a.is_out_of_sync_with_legacy, FALSE) AS applied
    ) AS limits
    WHERE u.user_id = $1
  ) AS "user_row: RawJson",
  (
    SELECT to_jsonb(t) || jsonb_build_object(
      'spend', t.spend + COALESCE((
           SELECT a.spend FROM "LiteLLM_AppliedBudget" AS a
           WHERE a.entity_type = 'team' AND a.entity_id = t.team_id AND a.budget_id = 'applied-own:team:' || t.team_id
       ), 0),
      'admins', COALESCE(to_jsonb(t.admins), '[]'::jsonb),
      'members', COALESCE(to_jsonb(t.members), '[]'::jsonb),
      'models', COALESCE(to_jsonb(t.models), '[]'::jsonb),
      'team_member_permissions', COALESCE(to_jsonb(t.team_member_permissions), '[]'::jsonb),
      'access_group_ids', COALESCE(to_jsonb(t.access_group_ids), '[]'::jsonb),
      'policies', COALESCE(to_jsonb(t.policies), '[]'::jsonb),
      'default_team_member_models', COALESCE(to_jsonb(t.default_team_member_models), '[]'::jsonb),
      'budget_reset_at', to_char(t.budget_reset_at, utc.format),
      'created_at', to_char(t.created_at, utc.format),
      'updated_at', to_char(t.updated_at, utc.format),
      'litellm_model_table', (
        SELECT (to_jsonb(m) - 'aliases') || jsonb_build_object(
          'model_aliases', m.aliases,
          'created_at', to_char(m.created_at, utc.format),
          'updated_at', to_char(m.updated_at, utc.format)
        )
        FROM "LiteLLM_ModelTable" m WHERE m.id = t.model_id
      ),
      'object_permission', (
        SELECT to_jsonb(op) || jsonb_build_object(
          'mcp_servers', COALESCE(to_jsonb(op.mcp_servers), '[]'::jsonb),
          'mcp_access_groups', COALESCE(to_jsonb(op.mcp_access_groups), '[]'::jsonb),
          'mcp_toolsets', COALESCE(to_jsonb(op.mcp_toolsets), '[]'::jsonb),
          'blocked_tools', COALESCE(to_jsonb(op.blocked_tools), '[]'::jsonb),
          'vector_stores', COALESCE(to_jsonb(op.vector_stores), '[]'::jsonb),
          'agents', COALESCE(to_jsonb(op.agents), '[]'::jsonb),
          'agent_access_groups', COALESCE(to_jsonb(op.agent_access_groups), '[]'::jsonb),
          'models', COALESCE(to_jsonb(op.models), '[]'::jsonb),
          'search_tools', COALESCE(to_jsonb(op.search_tools), '[]'::jsonb),
          'skills', COALESCE(to_jsonb(op.skills), '[]'::jsonb)
        )
        FROM "LiteLLM_ObjectPermissionTable" op WHERE op.object_permission_id = t.object_permission_id
      )
    )
    FROM "LiteLLM_TeamTable" t WHERE t.team_id = $2
  ) AS "team_row: RawJson",
  (
    SELECT to_jsonb(tm) || jsonb_build_object(
      'spend', tm.spend + COALESCE((
           SELECT a.spend FROM "LiteLLM_AppliedBudget" AS a
           WHERE a.id = 'legacy-link:team_member:' || length(tm.user_id) || ':' || tm.user_id || ':' || tm.team_id
       ), 0),
      'litellm_budget_table', (
        SELECT to_jsonb(b) || jsonb_build_object(
          'allowed_models', COALESCE(to_jsonb(b.allowed_models), '[]'::jsonb),
          'budget_reset_at', to_char(b.budget_reset_at, utc.format),
          'temp_budget_expiry', to_char(b.temp_budget_expiry, utc.format),
          'created_at', to_char(b.created_at, utc.format),
          'updated_at', to_char(b.updated_at, utc.format)
        )
        FROM "LiteLLM_BudgetTable" b WHERE b.budget_id = tm.budget_id
      )
    )
    FROM "LiteLLM_TeamMembership" tm WHERE tm.user_id = $3 AND tm.team_id = $2
  ) AS "membership_row: RawJson",
  (
    SELECT to_jsonb(o) || jsonb_build_object(
      'spend', o.spend + COALESCE((
           SELECT a.spend FROM "LiteLLM_AppliedBudget" AS a
           WHERE a.id = 'legacy-link:organization:' || o.organization_id
       ), 0),
      'models', COALESCE(to_jsonb(o.models), '[]'::jsonb),
      'created_at', to_char(o.created_at, utc.format),
      'updated_at', to_char(o.updated_at, utc.format),
      'litellm_budget_table', (
        SELECT to_jsonb(b) || jsonb_build_object(
          'allowed_models', COALESCE(to_jsonb(b.allowed_models), '[]'::jsonb),
          'budget_reset_at', to_char(b.budget_reset_at, utc.format),
          'temp_budget_expiry', to_char(b.temp_budget_expiry, utc.format),
          'created_at', to_char(b.created_at, utc.format),
          'updated_at', to_char(b.updated_at, utc.format)
        )
        FROM "LiteLLM_BudgetTable" b WHERE b.budget_id = o.budget_id
      ),
      'object_permission', (
        SELECT to_jsonb(op) || jsonb_build_object(
          'mcp_servers', COALESCE(to_jsonb(op.mcp_servers), '[]'::jsonb),
          'mcp_access_groups', COALESCE(to_jsonb(op.mcp_access_groups), '[]'::jsonb),
          'mcp_toolsets', COALESCE(to_jsonb(op.mcp_toolsets), '[]'::jsonb),
          'blocked_tools', COALESCE(to_jsonb(op.blocked_tools), '[]'::jsonb),
          'vector_stores', COALESCE(to_jsonb(op.vector_stores), '[]'::jsonb),
          'agents', COALESCE(to_jsonb(op.agents), '[]'::jsonb),
          'agent_access_groups', COALESCE(to_jsonb(op.agent_access_groups), '[]'::jsonb),
          'models', COALESCE(to_jsonb(op.models), '[]'::jsonb),
          'search_tools', COALESCE(to_jsonb(op.search_tools), '[]'::jsonb),
          'skills', COALESCE(to_jsonb(op.skills), '[]'::jsonb)
        )
        FROM "LiteLLM_ObjectPermissionTable" op WHERE op.object_permission_id = o.object_permission_id
      )
    )
    FROM "LiteLLM_OrganizationTable" o WHERE o.organization_id = $4
  ) AS "organization_row: RawJson",
  (
    SELECT to_jsonb(p) || jsonb_build_object(
      'spend', p.spend + COALESCE((
           SELECT a.spend FROM "LiteLLM_AppliedBudget" AS a
           WHERE a.id = 'legacy-link:project:' || p.project_id
       ), 0),
      'models', COALESCE(to_jsonb(p.models), '[]'::jsonb),
      'created_at', to_char(p.created_at, utc.format),
      'updated_at', to_char(p.updated_at, utc.format),
      'litellm_budget_table', (
        SELECT to_jsonb(b) || jsonb_build_object(
          'allowed_models', COALESCE(to_jsonb(b.allowed_models), '[]'::jsonb),
          'budget_reset_at', to_char(b.budget_reset_at, utc.format),
          'temp_budget_expiry', to_char(b.temp_budget_expiry, utc.format),
          'created_at', to_char(b.created_at, utc.format),
          'updated_at', to_char(b.updated_at, utc.format)
        )
        FROM "LiteLLM_BudgetTable" b WHERE b.budget_id = p.budget_id
      ),
      'object_permission', (
        SELECT to_jsonb(op) || jsonb_build_object(
          'mcp_servers', COALESCE(to_jsonb(op.mcp_servers), '[]'::jsonb),
          'mcp_access_groups', COALESCE(to_jsonb(op.mcp_access_groups), '[]'::jsonb),
          'mcp_toolsets', COALESCE(to_jsonb(op.mcp_toolsets), '[]'::jsonb),
          'blocked_tools', COALESCE(to_jsonb(op.blocked_tools), '[]'::jsonb),
          'vector_stores', COALESCE(to_jsonb(op.vector_stores), '[]'::jsonb),
          'agents', COALESCE(to_jsonb(op.agents), '[]'::jsonb),
          'agent_access_groups', COALESCE(to_jsonb(op.agent_access_groups), '[]'::jsonb),
          'models', COALESCE(to_jsonb(op.models), '[]'::jsonb),
          'search_tools', COALESCE(to_jsonb(op.search_tools), '[]'::jsonb),
          'skills', COALESCE(to_jsonb(op.skills), '[]'::jsonb)
        )
        FROM "LiteLLM_ObjectPermissionTable" op WHERE op.object_permission_id = p.object_permission_id
      )
    )
    FROM "LiteLLM_ProjectTable" p WHERE p.project_id = $5
  ) AS "project_row: RawJson"
FROM (SELECT 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"' AS format) AS utc
