SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT version FROM "LiteLLM_AgentsTable" WHERE agent_id = $1
) AS result
