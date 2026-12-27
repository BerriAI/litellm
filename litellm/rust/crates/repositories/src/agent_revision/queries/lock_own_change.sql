SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT id, resource_type, resource_id, team_id, team_created_at, kind, made_from, version, restored_from, status, created_by, created_at, decided_by, decided_at, note, config FROM "LiteLLM_AgentRevision" WHERE id = $1 AND kind IN ('proposal_create', 'proposal_edit') AND created_by = $2 AND created_at >= COALESCE((SELECT u.created_at AT TIME ZONE 'UTC' FROM "LiteLLM_UserTable" u WHERE u.user_id = $2), '-infinity'::timestamptz) FOR UPDATE
) AS result
