SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
    t.team_alias as team_alias,
    DATE(s."startTime") AS spend_date,
    SUM(s.spend) AS total_spend
FROM
    "LiteLLM_SpendLogs" s
LEFT JOIN
    "LiteLLM_TeamTable" t ON s.team_id = t.team_id
WHERE
    s."startTime" >= CURRENT_DATE - INTERVAL '30 days'
GROUP BY
    t.team_alias,
    DATE(s."startTime")
ORDER BY
    spend_date
) AS result
