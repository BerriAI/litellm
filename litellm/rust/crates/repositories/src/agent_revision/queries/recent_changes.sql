SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT c.*, a.agent_name FROM (SELECT page.* FROM unnest($1::text[]) AS wanted(of_kind) CROSS JOIN LATERAL (SELECT id, resource_type, resource_id, team_id, kind, made_from, version, restored_from, status, created_by, created_at, decided_by, decided_at FROM "LiteLLM_AgentRevision" WHERE kind = wanted.of_kind AND ($2::text IS NULL OR status = $2) AND ($3::text IS NULL OR resource_id = $3) AND ($4::timestamptz IS NULL OR (created_at, id) < ($4, $5)) ORDER BY created_at DESC, id DESC LIMIT 51) page ORDER BY created_at DESC, id DESC LIMIT 51) c LEFT JOIN "LiteLLM_AgentsTable" a ON a.agent_id = c.resource_id ORDER BY c.created_at DESC, c.id DESC
) AS result
