UPDATE "LiteLLM_AgentRevision" SET status = 'deployed', version = $2, decided_by = $3, decided_at = GREATEST(clock_timestamp(), created_at), note = $4 WHERE id = $1 AND status = 'proposed'
