INSERT INTO "LiteLLM_ServiceTable" (
    service_id, name, type, settings, source, auth, how_to_use, enabled,
    created_at, created_by, updated_at, updated_by
)
VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8,
    NOW() AT TIME ZONE 'UTC', $9, NOW() AT TIME ZONE 'UTC', $9
)
ON CONFLICT (name) DO NOTHING
