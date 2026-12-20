-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_RollupBatchLedger" (
    "id" TEXT NOT NULL,
    "backend_pid" INTEGER,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_RollupBatchLedger_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_RollupBatchLedger_created_at_idx" ON "LiteLLM_RollupBatchLedger"("created_at");

-- AddColumn (idempotent: a database that applied the CREATE TABLE above already has the column)
ALTER TABLE "LiteLLM_RollupBatchLedger" ADD COLUMN IF NOT EXISTS "backend_pid" INTEGER;
