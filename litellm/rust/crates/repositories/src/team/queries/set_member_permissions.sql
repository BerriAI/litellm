UPDATE "LiteLLM_TeamTable" AS t
SET team_member_permissions = batch.permissions,
    updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
FROM jsonb_to_recordset($1::jsonb) AS batch(team_id text, permissions text[])
WHERE t.team_id = batch.team_id
