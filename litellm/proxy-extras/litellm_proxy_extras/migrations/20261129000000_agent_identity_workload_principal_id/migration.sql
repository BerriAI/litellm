SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_AgentIdentity" ADD COLUMN IF NOT EXISTS "workload_principal_id" TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_AgentIdentity_provider_tenant_workload_principal_key" ON "LiteLLM_AgentIdentity"("provider", "tenant_id", "workload_principal_id");
