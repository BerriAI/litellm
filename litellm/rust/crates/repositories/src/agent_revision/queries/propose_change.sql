WITH result AS (
INSERT INTO "LiteLLM_AgentRevision" (id, resource_id, kind, made_from, team_id, team_created_at, status, created_by, config) VALUES ($1, $2, $3, $4, $5, $6::text::timestamptz, 'proposed', $7, $8) RETURNING id, resource_type, resource_id, team_id, team_created_at, kind, made_from, version, restored_from, status, created_by, created_at, decided_by, decided_at, note, config
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
