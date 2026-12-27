WITH result AS (
UPDATE "LiteLLM_AgentRevision" SET status = $3, decided_by = $2, note = $4, decided_at = GREATEST(clock_timestamp(), created_at) WHERE id = $1 AND status = 'proposed' RETURNING id, resource_type, resource_id, team_id, team_created_at, kind, made_from, version, restored_from, status, created_by, created_at, decided_by, decided_at, note, config
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
