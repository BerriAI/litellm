SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT EXISTS (
    SELECT 1 FROM "LiteLLM_TeamTable" WHERE metadata->>'team_member_budget_id' = $1
    UNION ALL SELECT 1 FROM "LiteLLM_VerificationToken" WHERE metadata->>'end_user_budget_id' = $1
    UNION ALL SELECT 1 FROM "LiteLLM_CustomerOrganizationTable" WHERE $1 = ANY(budget_template_ids)
    UNION ALL SELECT 1 FROM "LiteLLM_Config"
        WHERE param_name LIKE '%budget!_group!_ids' ESCAPE '!' AND jsonb_exists(
            CASE WHEN jsonb_typeof(param_value) = 'string' THEN (param_value #>> '{}')::jsonb ELSE param_value END, $1
        )
) AS referenced
) AS result
