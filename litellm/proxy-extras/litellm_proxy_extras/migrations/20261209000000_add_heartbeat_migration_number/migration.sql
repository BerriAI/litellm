SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_ProxyWorkerHeartbeat" ADD COLUMN IF NOT EXISTS "migration_number" INTEGER;
ALTER TABLE "LiteLLM_ProxyWorkerHeartbeat" ADD COLUMN IF NOT EXISTS "migration_number_stable_since" TIMESTAMP(3);
