SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_ProxyWorkerHeartbeat" ADD COLUMN IF NOT EXISTS "migration_number" INTEGER;
ALTER TABLE "LiteLLM_ProxyWorkerHeartbeat" ADD COLUMN IF NOT EXISTS "migration_number_stable_since" TIMESTAMP(3);

CREATE TABLE IF NOT EXISTS "LiteLLM_DeferredMigration" (
    "migration_name" TEXT NOT NULL,
    "applied_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_DeferredMigration_pkey" PRIMARY KEY ("migration_name")
);
