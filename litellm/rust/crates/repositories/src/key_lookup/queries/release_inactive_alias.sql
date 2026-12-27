UPDATE "LiteLLM_VerificationToken"
SET key_alias = NULL, updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
WHERE key_alias = $1 AND team_id = $2 AND user_id = $3
  AND (blocked IS TRUE OR expires <= ($4::timestamptz AT TIME ZONE 'UTC'))
