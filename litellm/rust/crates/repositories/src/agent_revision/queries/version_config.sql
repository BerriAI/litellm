SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT config FROM "LiteLLM_AgentRevision" WHERE resource_type = 'agent' AND resource_id = $1 AND version = $2
) AS result
