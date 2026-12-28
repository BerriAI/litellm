SELECT id,
       key_hash,
       agent_id,
       team_id,
       user_id,
       created_at,
       expires_at,
       max_expires_at,
       ended_at,
       end_reason,
       ended_at IS NULL AND expires_at > NOW() AT TIME ZONE 'UTC' AS "live!"
FROM "LiteLLM_AgentSession"
WHERE id = $1
