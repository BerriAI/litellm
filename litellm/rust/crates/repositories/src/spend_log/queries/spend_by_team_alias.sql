SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
    t.team_alias,
    SUM(s.spend) AS total_spend
FROM
    "LiteLLM_SpendLogs" s
LEFT JOIN
    "LiteLLM_TeamTable" t ON s.team_id = t.team_id
WHERE
    s."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
    AND s."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
GROUP BY
    t.team_alias
ORDER BY
    total_spend DESC
) AS result
