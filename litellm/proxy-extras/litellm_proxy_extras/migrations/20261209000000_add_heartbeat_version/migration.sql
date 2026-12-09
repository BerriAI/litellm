SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_ProxyWorkerHeartbeat" ADD COLUMN IF NOT EXISTS "litellm_version" TEXT;
ALTER TABLE "LiteLLM_ProxyWorkerHeartbeat" ADD COLUMN IF NOT EXISTS "version_stable_since" TIMESTAMP(3);
