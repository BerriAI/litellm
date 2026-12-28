SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_AgentApproval" (
    "approval_id" TEXT NOT NULL,
    "agent_id" TEXT NOT NULL,
    "team_id" TEXT NOT NULL,
    "user_id" TEXT NOT NULL,
    "service_id" TEXT NOT NULL,
    "request_hash" TEXT NOT NULL,
    "status" TEXT NOT NULL,
    "decided_by" TEXT,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "expires_at" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "LiteLLM_AgentApproval_pkey" PRIMARY KEY ("approval_id")
);

CREATE INDEX IF NOT EXISTS "LiteLLM_AgentApproval_request_hash_user_id_idx" ON "LiteLLM_AgentApproval"("request_hash", "user_id");
