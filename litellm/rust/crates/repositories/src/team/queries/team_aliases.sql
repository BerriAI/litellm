SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT team_id, team_alias FROM "LiteLLM_TeamTable"
) AS result
