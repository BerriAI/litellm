UPDATE "LiteLLM_AppGroupTable"
SET spend = spend + $2,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE app_group_id = $1
