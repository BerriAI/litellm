UPDATE "LiteLLM_TeamTable"
SET spend = spend + $2,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE team_id = $1
