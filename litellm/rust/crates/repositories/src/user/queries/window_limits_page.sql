SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT user_id, budget_limits FROM "LiteLLM_UserTable"
WHERE budget_limits IS NOT NULL AND user_id > $1
ORDER BY user_id LIMIT $2
) AS result
