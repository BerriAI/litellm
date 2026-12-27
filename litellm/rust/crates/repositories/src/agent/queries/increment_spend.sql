UPDATE "LiteLLM_AgentsTable"
SET spend = spend + $2,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE agent_id = $1
