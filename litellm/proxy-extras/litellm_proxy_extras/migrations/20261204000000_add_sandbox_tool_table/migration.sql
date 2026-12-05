SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_SandboxToolsTable" (
    "sandbox_tool_id" TEXT NOT NULL,
    "sandbox_tool_name" TEXT NOT NULL,
    "litellm_params" JSONB NOT NULL,
    "sandbox_tool_info" JSONB,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "LiteLLM_SandboxToolsTable_pkey" PRIMARY KEY ("sandbox_tool_id")
);

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_SandboxToolsTable_sandbox_tool_name_key" ON "LiteLLM_SandboxToolsTable"("sandbox_tool_name");
