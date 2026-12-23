SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_AgentPolicyTable" (
    "policy_id" TEXT NOT NULL,
    "scope_type" TEXT NOT NULL,
    "scope_id" TEXT NOT NULL DEFAULT '',
    "config" JSONB NOT NULL DEFAULT '{}',
    "locked_keys" TEXT[] DEFAULT ARRAY[]::TEXT[],
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "created_by" TEXT,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_by" TEXT,

    CONSTRAINT "LiteLLM_AgentPolicyTable_pkey" PRIMARY KEY ("policy_id")
);

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_AgentPolicyTable_scope_type_scope_id_key" ON "LiteLLM_AgentPolicyTable"("scope_type", "scope_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentPolicyTable_scope_type_idx" ON "LiteLLM_AgentPolicyTable"("scope_type");
