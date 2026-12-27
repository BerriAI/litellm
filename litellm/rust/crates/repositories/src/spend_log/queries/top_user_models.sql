SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
    model,
    SUM(spend) as total_spend,
    SUM(total_tokens) as total_tokens
FROM
    "LiteLLM_SpendLogs"
WHERE
    "user" = $1
GROUP BY
    model
ORDER BY
    total_spend DESC
LIMIT $2
) AS result
