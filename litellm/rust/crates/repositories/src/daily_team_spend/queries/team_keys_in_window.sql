SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT DISTINCT api_key FROM (
    SELECT api_key FROM "LiteLLM_DailyTeamSpend"
    WHERE team_id = ANY($1::text[]) AND date >= $2 AND date <= $3
    UNION ALL
    SELECT token AS api_key FROM "LiteLLM_VerificationToken" WHERE team_id = ANY($1::text[])
) owned
LIMIT $4
) AS result
