UPDATE "LiteLLM_ServiceTable"
SET type = $2,
    settings = $3,
    source = $4,
    auth = $5,
    how_to_use = $6,
    enabled = $7,
    updated_at = NOW() AT TIME ZONE 'UTC',
    updated_by = $8
WHERE name = $1
