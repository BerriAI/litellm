SELECT COUNT(*) AS "count!"
FROM (
    SELECT roster.position AS "position",
        roster.member->>'user_id' AS "user_id",
        COALESCE(NULLIF(roster.member->>'user_email', ''), u.user_email) AS "user_email",
        u.user_alias AS "user_alias",
        roster.member->>'role' AS "role",
        COALESCE(tm.spend, 0) AS "spend",
        GREATEST(COALESCE(tm.total_spend, 0), COALESCE(tm.spend, 0)) AS "total_spend",
        COALESCE(member_budget.max_budget, default_budget.max_budget) AS "max_budget",
        member_budget.budget_reset_at AS "budget_reset_at"
    FROM "LiteLLM_TeamTable" t
    CROSS JOIN LATERAL jsonb_array_elements(
        CASE WHEN jsonb_typeof(t.members_with_roles) = 'array' THEN t.members_with_roles ELSE '[]'::jsonb END
    ) WITH ORDINALITY AS roster(member, position)
    LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = roster.member->>'user_id'
    LEFT JOIN "LiteLLM_TeamMembership" tm ON tm.team_id = t.team_id AND tm.user_id = roster.member->>'user_id'
    LEFT JOIN "LiteLLM_BudgetTable" member_budget ON member_budget.budget_id = tm.budget_id
    LEFT JOIN "LiteLLM_BudgetTable" default_budget ON default_budget.budget_id = t.metadata->>'team_member_budget_id'
    WHERE t.team_id = $1
) AS members
WHERE NOT EXISTS (
    SELECT 1 FROM jsonb_array_elements($2::jsonb) AS terms(item)
    WHERE (CASE item ->> 'key'
        WHEN 'role.eq' THEN role = item->>'value'
        WHEN 'role.in' THEN role IN (SELECT jsonb_array_elements_text(item->'value'))
        WHEN 'user_id.eq' THEN user_id = item->>'value'
        WHEN 'user_id.in' THEN user_id IN (SELECT jsonb_array_elements_text(item->'value'))
        WHEN 'search' THEN EXISTS (
            SELECT 1 FROM jsonb_array_elements(item -> 'value') AS targets(entry)
            WHERE CASE entry->>0
                WHEN 'user_id' THEN user_id
                WHEN 'user_email' THEN user_email
                WHEN 'user_alias' THEN user_alias
            END ILIKE (entry->>1) ESCAPE '\'
        )
    END) IS NOT TRUE
)
