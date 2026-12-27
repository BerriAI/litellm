SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT team_id AS resource_id FROM "LiteLLM_DailyTeamSpend"
WHERE date BETWEEN $2 AND $1 AND team_id > $4 AND ($5::text IS NULL OR team_id <= $5) AND team_id <> '' AND octet_length(team_id) <= 1024
ORDER BY team_id LIMIT $3::int
) AS result
