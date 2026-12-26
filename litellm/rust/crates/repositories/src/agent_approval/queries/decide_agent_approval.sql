UPDATE "LiteLLM_AgentApproval" AS a
SET status = $3,
    decided_by = $4,
    expires_at = CASE a.status
        WHEN 'pending' THEN NOW() AT TIME ZONE 'UTC' + make_interval(secs => $5)
        ELSE a.expires_at
    END
WHERE a.approval_id = $1
  AND a.agent_id = $2
  AND (a.status IN ('pending', 'approved') OR a.status = $3)
  AND a.expires_at > NOW() AT TIME ZONE 'UTC'
RETURNING a.approval_id,
          a.team_id,
          a.user_id,
          a.status,
          a.expires_at
