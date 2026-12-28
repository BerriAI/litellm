WITH renewed AS (
    UPDATE "LiteLLM_AgentSession"
    SET expires_at = LEAST(NOW() AT TIME ZONE 'UTC' + make_interval(secs => $2), max_expires_at)
    WHERE id = $1
      AND ended_at IS NULL
      AND expires_at > NOW() AT TIME ZONE 'UTC'
    RETURNING key_hash, expires_at, max_expires_at
)
UPDATE "LiteLLM_VerificationToken" AS k
SET expires = renewed.expires_at,
    updated_at = NOW() AT TIME ZONE 'UTC'
FROM renewed
WHERE k.token = renewed.key_hash
RETURNING renewed.expires_at, renewed.max_expires_at
