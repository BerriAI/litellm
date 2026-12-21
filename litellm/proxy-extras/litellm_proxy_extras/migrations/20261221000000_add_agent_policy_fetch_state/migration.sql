SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_AgentPolicyFetchState" (
    "key_hash" TEXT NOT NULL,
    "harness" TEXT NOT NULL DEFAULT 'claude_code',
    "key_alias" TEXT,
    "user_id" TEXT,
    "team_id" TEXT,
    "org_id" TEXT,
    "policy_checksum" TEXT NOT NULL,
    "layers_applied" TEXT[] DEFAULT ARRAY[]::TEXT[],
    "last_status_code" INTEGER NOT NULL DEFAULT 200,
    "last_fetched_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_AgentPolicyFetchState_pkey" PRIMARY KEY ("key_hash", "harness")
);

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentPolicyFetchState_team_id_harness_idx" ON "LiteLLM_AgentPolicyFetchState"("team_id", "harness");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentPolicyFetchState_org_id_harness_idx" ON "LiteLLM_AgentPolicyFetchState"("org_id", "harness");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentPolicyFetchState_policy_checksum_idx" ON "LiteLLM_AgentPolicyFetchState"("policy_checksum");
