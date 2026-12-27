SELECT COUNT(*) AS "locked!" FROM (
    SELECT 1 AS locked FROM "LiteLLM_ModelAccessGroupBudgetTable" WHERE budget_id = ANY($1::text[]) ORDER BY access_group_name COLLATE "C" FOR UPDATE
) AS locked_rows
