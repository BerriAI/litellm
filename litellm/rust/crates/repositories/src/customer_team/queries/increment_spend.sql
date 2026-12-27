UPDATE "LiteLLM_CustomerTeamTable"
SET spend = spend + $2,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE customer_team_id = $1
