SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_ResourceDiscoverySource" (
    "source_id" UUID PRIMARY KEY,
    "installation_id" UUID NOT NULL,
    "name" TEXT NOT NULL,
    "identity_ref" TEXT NOT NULL,
    "scope" TEXT NOT NULL,
    "quota" TEXT NOT NULL,
    "provider" TEXT NOT NULL,
    "resource_type" TEXT NOT NULL,
    "account" TEXT,
    "project" TEXT,
    "region" TEXT,
    "project_number" TEXT,
    "revision" BIGINT NOT NULL DEFAULT 1,
    "inventory_revision" BIGINT NOT NULL DEFAULT 0,
    "interval_seconds" INTEGER NOT NULL,
    "crashes" INTEGER NOT NULL DEFAULT 0,
    "failures" INTEGER NOT NULL DEFAULT 0,
    "state" TEXT NOT NULL DEFAULT 'active',
    "due" TIMESTAMPTZ(6) NOT NULL,
    "sync_requested" TIMESTAMPTZ(6),
    "retry_after" TIMESTAMPTZ(6),
    "scan_id" UUID, "expires" TIMESTAMPTZ(6),
    "pending" UUID,
    "resolved_by" TEXT, "resolved_at" TIMESTAMPTZ(6),
    "attempted" TIMESTAMPTZ(6),
    "successful_start" TIMESTAMPTZ(6), "successful_finish" TIMESTAMPTZ(6),
    "result" TEXT, "error" TEXT
);

CREATE INDEX IF NOT EXISTS "discovery_due" ON "LiteLLM_ResourceDiscoverySource"("installation_id", "state", "due");
CREATE INDEX IF NOT EXISTS "discovery_quota" ON "LiteLLM_ResourceDiscoverySource"("installation_id", "quota");

CREATE UNIQUE INDEX IF NOT EXISTS "discovery_claim" ON "LiteLLM_ResourceDiscoverySource" ("installation_id") WHERE "scan_id" IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS "discovery_scope" ON "LiteLLM_ResourceDiscoverySource" ("installation_id", "resource_type", "scope") WHERE "state" <> 'retired';
CREATE UNIQUE INDEX IF NOT EXISTS "discovery_name" ON "LiteLLM_ResourceDiscoverySource" ("installation_id", "name") WHERE "state" <> 'retired';
