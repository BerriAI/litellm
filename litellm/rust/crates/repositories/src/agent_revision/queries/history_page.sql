SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT "id", "config" FROM "LiteLLM_AgentRevision" WHERE "config" IS NOT NULL AND "id" > $1 ORDER BY "id" LIMIT 100
) AS result
