SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT id, resource_type, resource_id, team_id, team_created_at, kind, made_from, version, restored_from, status, created_by, created_at, decided_by, decided_at, note, config FROM "LiteLLM_AgentRevision" WHERE id = $1 FOR UPDATE
) AS result
