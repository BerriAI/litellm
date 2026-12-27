UPDATE "LiteLLM_AppTable"
SET spend = spend + $2,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE app_id = $1
