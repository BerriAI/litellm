SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT team_id, budget_limits FROM "LiteLLM_TeamTable"
WHERE budget_limits IS NOT NULL AND team_id > $1
ORDER BY team_id LIMIT $2
) AS result
