SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT c.*, a.agent_name FROM (SELECT id, resource_type, resource_id, team_id, kind, made_from, version, restored_from, status, created_by, created_at, decided_by, decided_at FROM "LiteLLM_AgentRevision" WHERE resource_type = 'agent' AND resource_id = $1 AND status = 'deployed' AND ($2::int IS NULL OR version < $2) ORDER BY version DESC LIMIT 51) c LEFT JOIN "LiteLLM_AgentsTable" a ON a.agent_id = c.resource_id ORDER BY c.version DESC
) AS result
