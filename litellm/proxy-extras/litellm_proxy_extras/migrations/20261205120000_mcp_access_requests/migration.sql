SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_MCPServerTable" ADD COLUMN IF NOT EXISTS "discoverable" BOOLEAN NOT NULL DEFAULT false;

CREATE TABLE IF NOT EXISTS "LiteLLM_MCPAccessRequest" (
    "request_id" TEXT NOT NULL,
    "server_id" TEXT NOT NULL,
    "server_name" TEXT,
    "target_type" TEXT NOT NULL DEFAULT 'user',
    "target_user_id" TEXT,
    "team_id" TEXT,
    "team_alias" TEXT,
    "requested_by" TEXT NOT NULL,
    "requested_by_email" TEXT,
    "reason" TEXT,
    "status" TEXT NOT NULL DEFAULT 'pending',
    "reviewed_by" TEXT,
    "reviewed_at" TIMESTAMP(3),
    "review_notes" TEXT,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL,
    CONSTRAINT "LiteLLM_MCPAccessRequest_pkey" PRIMARY KEY ("request_id"),
    CONSTRAINT "LiteLLM_MCPAccessRequest_target_check" CHECK (
        ("target_type" = 'user' AND "target_user_id" IS NOT NULL AND "team_id" IS NULL)
        OR ("target_type" = 'team' AND "target_user_id" IS NULL AND "team_id" IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS "LiteLLM_MCPAccessRequest_status_created_at_idx" ON "LiteLLM_MCPAccessRequest" ("status", "created_at");
CREATE INDEX IF NOT EXISTS "LiteLLM_MCPAccessRequest_team_id_status_idx" ON "LiteLLM_MCPAccessRequest" ("team_id", "status");
CREATE INDEX IF NOT EXISTS "LiteLLM_MCPAccessRequest_server_id_status_idx" ON "LiteLLM_MCPAccessRequest" ("server_id", "status");
CREATE INDEX IF NOT EXISTS "LiteLLM_MCPAccessRequest_requested_by_idx" ON "LiteLLM_MCPAccessRequest" ("requested_by");
CREATE INDEX IF NOT EXISTS "LiteLLM_MCPAccessRequest_target_user_id_status_idx" ON "LiteLLM_MCPAccessRequest" ("target_user_id", "status");
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_MCPAccessRequest_pending_user_server_idx" ON "LiteLLM_MCPAccessRequest" ("target_user_id", "server_id") WHERE "status" = 'pending' AND "target_type" = 'user';
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_MCPAccessRequest_pending_team_server_idx" ON "LiteLLM_MCPAccessRequest" ("team_id", "server_id") WHERE "status" = 'pending' AND "target_type" = 'team';
