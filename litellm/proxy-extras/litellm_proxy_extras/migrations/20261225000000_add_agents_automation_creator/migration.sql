SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_AgentsAutomationCreator" (
    "automation_id" TEXT NOT NULL,
    "upstream_url" TEXT NOT NULL,
    "create_context" JSONB NOT NULL,
    "last_invocation_id" TEXT,
    "scheduled_runs_done" BOOLEAN NOT NULL DEFAULT false,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "poll_lease_expires_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_AgentsAutomationCreator_pkey" PRIMARY KEY ("automation_id")
);

-- CreateIndex
CREATE INDEX IF NOT EXISTS "idx_agents_automation_creator_poll_lease" ON "LiteLLM_AgentsAutomationCreator"("poll_lease_expires_at");

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_AgentsAutomationRun" (
    "invocation_id" TEXT NOT NULL,
    "automation_id" TEXT NOT NULL,
    "invoked_by" JSONB,
    "claimed_at" TIMESTAMP(3),
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_AgentsAutomationRun_pkey" PRIMARY KEY ("invocation_id")
);

-- CreateIndex
CREATE INDEX IF NOT EXISTS "idx_agents_automation_run_automation" ON "LiteLLM_AgentsAutomationRun"("automation_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "idx_agents_automation_run_created_at" ON "LiteLLM_AgentsAutomationRun"("created_at");

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_AgentsAutomationWatch" (
    "watch_id" TEXT NOT NULL,
    "session_id" TEXT NOT NULL,
    "upstream_url" TEXT NOT NULL,
    "create_context" JSONB NOT NULL,
    "created_from" INTEGER NOT NULL,
    "created_before" INTEGER NOT NULL,
    "sweep_lease_expires_at" TIMESTAMP(3) NOT NULL,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_AgentsAutomationWatch_pkey" PRIMARY KEY ("watch_id")
);

-- CreateIndex
CREATE INDEX IF NOT EXISTS "idx_agents_automation_watch_sweep_lease" ON "LiteLLM_AgentsAutomationWatch"("sweep_lease_expires_at");
