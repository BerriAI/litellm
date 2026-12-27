WITH result AS (
    WITH project_keys AS (
        SELECT token FROM "LiteLLM_VerificationToken" WHERE project_id = $1
        UNION
        SELECT token FROM "LiteLLM_DeletedVerificationToken"
        WHERE project_id = $1
        AND team_id IS NOT DISTINCT FROM (SELECT team_id FROM "LiteLLM_ProjectTable" WHERE project_id = $1)
    )
    SELECT daily.model AS model, SUM(daily.spend) AS spend
    FROM "LiteLLM_DailyUserSpend" AS daily
    WHERE daily.api_key IN (
        SELECT token FROM project_keys
        UNION
        SELECT token FROM "LiteLLM_DeprecatedVerificationToken"
        WHERE active_token_id IN (SELECT token FROM project_keys)
    )
    AND daily.spend > 0
    AND daily.model <> ''
    GROUP BY daily.model
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
