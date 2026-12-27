SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT token, budget_limits FROM "LiteLLM_VerificationToken"
WHERE budget_limits IS NOT NULL AND token > $1
ORDER BY token LIMIT $2
) AS result
