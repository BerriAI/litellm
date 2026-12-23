WITH inserted AS (
    INSERT INTO "LiteLLM_UserTable" AS u (
        user_id,
        user_email,
        sso_user_id,
        user_role,
        max_budget,
        budget_duration,
        budget_reset_at,
        models,
        budget_limits,
        tpm_limit,
        rpm_limit,
        max_parallel_requests,
        user_alias,
        team_id,
        organization_id,
        object_permission_id,
        password_reset_required,
        metadata,
        allowed_cache_controls,
        policies,
        model_max_budget,
        created_at,
        updated_at
    )
    VALUES (
        $1,
        CASE
            WHEN $3::bool OR NOT EXISTS (
                SELECT 1
                FROM "LiteLLM_UserTable"
                WHERE lower(user_email) = lower($2)
                  AND user_id <> $1
            ) THEN $2
        END,
        $4,
        $5,
        $6,
        $7,
        $8,
        $9,
        $10,
        $11,
        $12,
        $13,
        $14,
        $15,
        $16,
        $17,
        $18,
        COALESCE($19::jsonb, '{}'),
        COALESCE($20::text[], '{}'),
        COALESCE($21::text[], '{}'),
        COALESCE($22::jsonb, '{}'),
        NOW() AT TIME ZONE 'UTC',
        NOW() AT TIME ZONE 'UTC'
    )
    ON CONFLICT DO NOTHING
    RETURNING u.*
), state AS (
    SELECT COALESCE(
        (SELECT mode || ':' || phase FROM "LiteLLM_AppliedBudgetMigration" WHERE id = 'applied_budgets'),
        'off:done'
    ) AS at
), budget AS (
    INSERT INTO "LiteLLM_BudgetTable" (
        budget_id,
        max_budget,
        budget_duration,
        budget_reset_at,
        tpm_limit,
        rpm_limit,
        max_parallel_requests,
        model_max_budget,
        created_by,
        updated_by,
        updated_at
    )
    SELECT 'applied-own:user:' || u.user_id,
           u.max_budget,
           u.budget_duration,
           TIMESTAMP '9999-12-31 00:00:00',
           u.tpm_limit,
           u.rpm_limit,
           u.max_parallel_requests,
           u.model_max_budget,
           'applied_budgets',
           'applied_budgets',
           NOW() AT TIME ZONE 'UTC'
    FROM inserted AS u
    CROSS JOIN state
    WHERE state.at IN ('on:copying_limits', 'on:moving_spend', 'on:done')
      AND (
          u.max_budget IS NOT NULL
          OR u.budget_duration IS NOT NULL
          OR u.tpm_limit IS NOT NULL
          OR u.rpm_limit IS NOT NULL
          OR u.max_parallel_requests IS NOT NULL
          OR u.model_max_budget <> '{}'
      )
    ON CONFLICT (budget_id) DO NOTHING
    RETURNING budget_id
), applied AS (
    INSERT INTO "LiteLLM_AppliedBudget" (id, entity_type, entity_id, budget_id, budget_reset_at, updated_at)
    SELECT gen_random_uuid()::text, 'user', u.user_id, budget.budget_id, u.budget_reset_at, NOW() AT TIME ZONE 'UTC'
    FROM inserted AS u
    CROSS JOIN budget
    ON CONFLICT (entity_type, entity_id, budget_id) DO NOTHING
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
       u.max_budget,
       u.rollover_max_budget,
       u.rollover_credit,
       u.budget_limits AS "budget_limits: RawJson",
       u.spend AS "spend!",
       u.user_email,
       COALESCE(u.models, '{}') AS "models!",
       u.metadata AS "metadata!: RawJson",
       u.max_parallel_requests,
       u.tpm_limit,
       u.rpm_limit,
       u.budget_duration,
       u.budget_reset_at,
       COALESCE(u.allowed_cache_controls, '{}') AS "allowed_cache_controls!",
       COALESCE(u.policies, '{}') AS "policies!",
       u.model_spend AS "model_spend!: RawJson",
       u.model_max_budget AS "model_max_budget!: RawJson",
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
FROM inserted AS u
