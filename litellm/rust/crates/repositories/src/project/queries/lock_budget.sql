SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT budget_id FROM "LiteLLM_ProjectTable" WHERE project_id = $1 FOR UPDATE
) AS result
