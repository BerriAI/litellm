SET LOCAL lock_timeout = '10s';

-- CreateTable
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

-- CreateIndex
CREATE INDEX IF NOT EXISTS "discovery_missing" ON "LiteLLM_ResourceDiscoveryInventory"("source_id", "resource_type", "missing_since");

-- AddForeignKey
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
