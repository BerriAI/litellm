UPDATE "LiteLLM_ProjectTable"
SET spend = spend + $2,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE project_id = $1
