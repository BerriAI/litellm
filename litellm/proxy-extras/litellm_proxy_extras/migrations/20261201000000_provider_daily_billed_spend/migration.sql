SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ProviderDailyBilledSpend" (
    "provider" TEXT NOT NULL,
    "date" TEXT NOT NULL,
    "billed_spend" DOUBLE PRECISION NOT NULL,
    "scope" TEXT NOT NULL,
    "fetched_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_ProviderDailyBilledSpend_pkey" PRIMARY KEY ("provider", "date")
);
