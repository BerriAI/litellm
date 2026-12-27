SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT (metadata -> $1::text)::text AS allocations FROM "LiteLLM_ProjectTable"
    WHERE metadata -> $1::text IS NOT NULL AND project_id <> $2
) AS result
