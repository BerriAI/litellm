SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT team_id AS id FROM "LiteLLM_TeamTable" WHERE team_id > $1 ORDER BY team_id LIMIT $2
) AS result
