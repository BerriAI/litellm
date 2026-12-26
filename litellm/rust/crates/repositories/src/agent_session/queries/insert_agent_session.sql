INSERT INTO "LiteLLM_AgentSession" (
    id,
    key_hash,
    agent_id,
    team_id,
    user_id,
    requested_models,
    requested_mcp_servers,
    requested_services,
    metadata,
    created_at,
    expires_at,
    max_expires_at
)
VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8, $9,
    NOW() AT TIME ZONE 'UTC',
    NOW() AT TIME ZONE 'UTC' + make_interval(secs => $10),
    NOW() AT TIME ZONE 'UTC' + make_interval(secs => $11)
)
RETURNING expires_at, max_expires_at
