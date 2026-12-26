SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_AgentSession" (
    "id" TEXT NOT NULL,
    "key_hash" TEXT NOT NULL,
    "agent_id" TEXT NOT NULL,
    "team_id" TEXT NOT NULL,
    "user_id" TEXT,
    "requested_models" TEXT[] DEFAULT ARRAY[]::TEXT[],
    "requested_mcp_servers" TEXT[] DEFAULT ARRAY[]::TEXT[],
    "metadata" JSONB NOT NULL DEFAULT '{}',
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "expires_at" TIMESTAMP(3) NOT NULL,
    "max_expires_at" TIMESTAMP(3) NOT NULL,
    "ended_at" TIMESTAMP(3),
    "end_reason" TEXT,

    CONSTRAINT "LiteLLM_AgentSession_pkey" PRIMARY KEY ("id")
);

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_AgentSession_key_hash_key" ON "LiteLLM_AgentSession"("key_hash");

CREATE INDEX IF NOT EXISTS "LiteLLM_AgentSession_agent_id_ended_at_expires_at_idx" ON "LiteLLM_AgentSession"("agent_id", "ended_at", "expires_at");
