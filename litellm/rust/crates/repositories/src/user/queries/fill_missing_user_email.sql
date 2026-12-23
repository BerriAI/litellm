WITH free AS (
    SELECT $3::bool OR NOT EXISTS (
        SELECT 1
        FROM "LiteLLM_UserTable"
        WHERE lower(user_email) = lower($2)
          AND user_id <> $1
    ) AS free
), filled AS (
    UPDATE "LiteLLM_UserTable"
    SET user_email = $2,
        updated_at = NOW() AT TIME ZONE 'UTC'
    WHERE user_id = $1
      AND user_email IS NULL
      AND (SELECT free FROM free)
    RETURNING *
)
SELECT u.user_id AS "user_id!",
       u.user_alias,
       u.team_id,
       u.sso_user_id,
       u.organization_id,
       u.object_permission_id,
       u.password_reset_required,
       u.last_breach_check_at,
       COALESCE(u.teams, '{}') AS "teams!",
       u.user_role,
       CASE WHEN limits.applied THEN b.max_budget ELSE u.max_budget END AS max_budget,
       CASE WHEN limits.applied THEN b.rollover_max_budget ELSE u.rollover_max_budget END AS rollover_max_budget,
       CASE WHEN limits.applied THEN a.rollover_credit ELSE u.rollover_credit END AS rollover_credit,
       u.budget_limits AS "budget_limits: RawJson",
       u.spend + COALESCE(a.spend, 0) AS "spend!",
       u.user_email,
       COALESCE(u.models, '{}') AS "models!",
       u.metadata AS "metadata!: RawJson",
       CASE WHEN limits.applied THEN b.max_parallel_requests ELSE u.max_parallel_requests END AS max_parallel_requests,
       CASE WHEN limits.applied THEN b.tpm_limit ELSE u.tpm_limit END AS tpm_limit,
       CASE WHEN limits.applied THEN b.rpm_limit ELSE u.rpm_limit END AS rpm_limit,
       CASE WHEN limits.applied THEN b.budget_duration ELSE u.budget_duration END AS budget_duration,
       CASE WHEN limits.applied THEN a.budget_reset_at ELSE u.budget_reset_at END AS budget_reset_at,
       COALESCE(u.allowed_cache_controls, '{}') AS "allowed_cache_controls!",
       COALESCE(u.policies, '{}') AS "policies!",
       u.model_spend AS "model_spend!: RawJson",
       CASE WHEN limits.applied THEN COALESCE(b.model_max_budget, '{}') ELSE u.model_max_budget END AS "model_max_budget!: RawJson",
       u.created_at,
       u.updated_at,
       COALESCE(
           (SELECT jsonb_agg(to_jsonb(m) || jsonb_build_object('spend', m.spend + COALESCE((
           SELECT a.spend FROM "LiteLLM_AppliedBudget" AS a
           WHERE a.id = 'legacy-link:organization_member:' || length(m.user_id) || ':' || m.user_id || ':' || m.organization_id
       ), 0))
                             ORDER BY m.organization_id)
            FROM "LiteLLM_OrganizationMembership" AS m
            WHERE m.user_id = u.user_id),
           '[]'
       ) AS "organization_memberships!: Json<Vec<OrganizationMembership>>"
FROM filled AS u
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
