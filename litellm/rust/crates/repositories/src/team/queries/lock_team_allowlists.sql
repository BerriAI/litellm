SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT team_id FROM "LiteLLM_TeamTable" WHERE $1 = ANY("models") ORDER BY team_id COLLATE "C" FOR UPDATE
) AS result
