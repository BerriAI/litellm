SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT DISTINCT api_key FROM (
    SELECT api_key FROM "LiteLLM_DailyUserSpend"
    WHERE user_id = $1 AND date >= $2 AND date <= $3
    UNION ALL
    SELECT token AS api_key FROM "LiteLLM_VerificationToken" WHERE user_id = $1
) owned
LIMIT $4
) AS result
