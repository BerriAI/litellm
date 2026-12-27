SET LOCAL lock_timeout = '10s';
CREATE TABLE IF NOT EXISTS "LiteLLM_ResourceDiscoverySource" (
    "source_id" UUID PRIMARY KEY,
    "name" TEXT NOT NULL,
    "credential_name" TEXT NOT NULL,
    "scope" TEXT NOT NULL,
    "provider" TEXT NOT NULL,
    "resource_type" TEXT NOT NULL,
    "account" TEXT,
    "project" TEXT,
    "region" TEXT,
    "project_number" TEXT,
    "revision" BIGINT NOT NULL DEFAULT 1, "inventory_revision" BIGINT NOT NULL DEFAULT 0,
    "interval_seconds" INTEGER NOT NULL,
    "crashes" INTEGER NOT NULL DEFAULT 0, "failures" INTEGER NOT NULL DEFAULT 0,
    "state" TEXT NOT NULL DEFAULT 'active',
    "due" TIMESTAMPTZ(6) NOT NULL,
    "retry_after" TIMESTAMPTZ(6),
    "scan_id" UUID, "expires" TIMESTAMPTZ(6),
    "attempted" TIMESTAMPTZ(6),
    "successful_finish" TIMESTAMPTZ(6),
    "result" TEXT, "error" TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS "discovery_claim" ON "LiteLLM_ResourceDiscoverySource" ((true)) WHERE "scan_id" IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS "discovery_scope" ON "LiteLLM_ResourceDiscoverySource" ("resource_type", "scope") WHERE "state" <> 'retired';
CREATE UNIQUE INDEX IF NOT EXISTS "discovery_name" ON "LiteLLM_ResourceDiscoverySource" ("name") WHERE "state" <> 'retired';
CREATE TABLE IF NOT EXISTS "LiteLLM_ResourceDiscoveryInventory" (
    "source_id" UUID NOT NULL,
    "resource_type" TEXT NOT NULL,
    "external_id" TEXT NOT NULL,
    "name" TEXT NOT NULL,
    "version" TEXT,
    "first_seen" TIMESTAMPTZ(6) NOT NULL,
    "last_seen" TIMESTAMPTZ(6) NOT NULL,
    "missing_since" TIMESTAMPTZ(6),
    CONSTRAINT "discovery_inventory_pk" PRIMARY KEY ("source_id","resource_type","external_id")
);
CREATE INDEX IF NOT EXISTS "discovery_missing" ON "LiteLLM_ResourceDiscoveryInventory"("source_id", "resource_type", "missing_since");
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT FROM pg_constraint
        WHERE conrelid = '"LiteLLM_ResourceDiscoveryInventory"'::regclass
          AND conname = 'LiteLLM_ResourceDiscoveryInventory_source_id_fkey'
    ) THEN
        ALTER TABLE "LiteLLM_ResourceDiscoveryInventory"
            ADD CONSTRAINT "LiteLLM_ResourceDiscoveryInventory_source_id_fkey"
            FOREIGN KEY ("source_id") REFERENCES "LiteLLM_ResourceDiscoverySource"("source_id")
            ON DELETE RESTRICT ON UPDATE CASCADE;
    END IF;
END $$;
