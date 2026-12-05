CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_MCPAccessRequest_pending_user_server_idx"
ON "LiteLLM_MCPAccessRequest" ("target_user_id", "server_id")
WHERE "status" = 'pending' AND "target_type" = 'user';

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_MCPAccessRequest_pending_team_server_idx"
ON "LiteLLM_MCPAccessRequest" ("team_id", "server_id")
WHERE "status" = 'pending' AND "target_type" = 'team';
