SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT (metadata -> $1::text)::text AS allocations FROM "LiteLLM_TeamTable"
    WHERE metadata -> $1::text IS NOT NULL AND team_id <> $2
) AS result
