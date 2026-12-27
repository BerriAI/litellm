SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT EXISTS (
        SELECT 1 FROM "LiteLLM_VerificationToken" WHERE budget_id = $1
        UNION ALL SELECT 1 FROM "LiteLLM_EndUserTable" WHERE budget_id = $1
        UNION ALL SELECT 1 FROM "LiteLLM_OrganizationTable" WHERE budget_id = $1
        UNION ALL SELECT 1 FROM "LiteLLM_ProjectTable" WHERE budget_id = $1
        UNION ALL SELECT 1 FROM "LiteLLM_TagTable" WHERE budget_id = $1
        UNION ALL SELECT 1 FROM "LiteLLM_ModelAccessGroupBudgetTable" WHERE budget_id = $1
        UNION ALL SELECT 1 FROM "LiteLLM_TeamMembership" WHERE budget_id = $1
        UNION ALL SELECT 1 FROM "LiteLLM_OrganizationMembership" WHERE budget_id = $1
        UNION ALL SELECT 1 FROM "LiteLLM_TeamTable" WHERE metadata->>'team_member_budget_id' = $1
        UNION ALL SELECT 1 FROM "LiteLLM_VerificationToken" WHERE metadata->>'end_user_budget_id' = $1
    ) AS referenced
) AS result
