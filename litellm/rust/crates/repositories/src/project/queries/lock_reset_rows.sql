SELECT COUNT(*) AS "locked!" FROM (
    SELECT 1 AS locked FROM "LiteLLM_ProjectTable" WHERE budget_id = ANY($1::text[]) ORDER BY project_id COLLATE "C" FOR UPDATE
) AS locked_rows
