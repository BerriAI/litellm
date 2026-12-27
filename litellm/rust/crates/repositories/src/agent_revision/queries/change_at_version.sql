SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT id, resource_type, resource_id, team_id, team_created_at, kind, made_from, version, restored_from, status, created_by, created_at, decided_by, decided_at, note, config FROM "LiteLLM_AgentRevision" WHERE resource_type = 'agent' AND resource_id = $1 AND version = $2
) AS result
