UPDATE "LiteLLM_TagTable"
SET spend = spend + $2,
    updated_at = CURRENT_TIMESTAMP AT TIME ZONE 'UTC'
WHERE tag_name = $1
