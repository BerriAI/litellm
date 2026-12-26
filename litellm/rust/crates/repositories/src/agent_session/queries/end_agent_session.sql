WITH ended AS (
    UPDATE "LiteLLM_AgentSession"
    SET ended_at = COALESCE(ended_at, NOW() AT TIME ZONE 'UTC'),
        end_reason = COALESCE(end_reason, $2)
    WHERE id = $1
    RETURNING key_hash
)
DELETE FROM "LiteLLM_VerificationToken" AS k
USING ended
WHERE k.token = ended.key_hash
