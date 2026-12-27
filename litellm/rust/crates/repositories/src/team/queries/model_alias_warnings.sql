SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT team_alias, team_id, COALESCE(models, '{}') AS models
    FROM "LiteLLM_TeamTable" WHERE models && $1::text[] LIMIT $2
) AS result
