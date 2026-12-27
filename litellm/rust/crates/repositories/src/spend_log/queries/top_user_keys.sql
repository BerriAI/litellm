WITH result AS (
WITH top_api_keys AS (
    SELECT
        api_key,
        SUM(spend) as total_spend
    FROM
        "LiteLLM_SpendLogs"
    WHERE
        "user" = $1
    GROUP BY
        api_key
    ORDER BY
        total_spend DESC
    LIMIT $2  -- Adjust this number to get more or fewer top keys
)
SELECT
    t.api_key,
    t.total_spend,
    v.key_alias,
    v.key_name
FROM
    top_api_keys t
LEFT JOIN
    "LiteLLM_VerificationToken" v ON t.api_key = v.token
ORDER BY
    t.total_spend DESC
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
