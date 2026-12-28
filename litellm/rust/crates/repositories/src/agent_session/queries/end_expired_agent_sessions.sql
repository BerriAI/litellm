WITH expired AS (
    SELECT id
    FROM "LiteLLM_AgentSession"
    WHERE agent_id = $1
      AND ended_at IS NULL
      AND expires_at <= NOW() AT TIME ZONE 'UTC'
    ORDER BY expires_at
    LIMIT $2
    FOR UPDATE SKIP LOCKED
),
ended AS (
    UPDATE "LiteLLM_AgentSession" AS s
    SET ended_at = NOW() AT TIME ZONE 'UTC',
        end_reason = 'expired'
    FROM expired
    WHERE s.id = expired.id
    RETURNING s.key_hash
)
DELETE FROM "LiteLLM_VerificationToken" AS k
USING ended
WHERE k.token = ended.key_hash
