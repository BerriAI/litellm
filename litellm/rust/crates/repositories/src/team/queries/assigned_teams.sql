SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT team_id FROM "LiteLLM_TeamTable" WHERE team_id = ANY($1::text[])
) AS result
