SELECT a.approval_id,
       a.team_id,
       a.user_id,
       a.status,
       a.expires_at
FROM "LiteLLM_AgentApproval" AS a
WHERE a.approval_id = $1
  AND a.agent_id = $2
