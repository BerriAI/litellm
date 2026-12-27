SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT "team_id", "metadata" FROM "LiteLLM_TeamTable"
) AS result
