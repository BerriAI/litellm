SET LOCAL lock_timeout = '10s';

-- AlterTable
ALTER TABLE "LiteLLM_AgentsTable" ADD COLUMN IF NOT EXISTS "version" INTEGER NOT NULL DEFAULT 0;

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ResourceVersion" (
    "id" TEXT NOT NULL,
    "resource_type" TEXT NOT NULL,
    "resource_id" TEXT NOT NULL,
    "version" INTEGER NOT NULL,
    "kind" TEXT NOT NULL DEFAULT 'deployed',
    "config" JSONB,
    "created_by" TEXT NOT NULL,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_ResourceVersion_pkey" PRIMARY KEY ("id"),
    CONSTRAINT "LiteLLM_ResourceVersion_kind_check" CHECK ("kind" IN ('deployed', 'tombstone')),
    CONSTRAINT "LiteLLM_ResourceVersion_tombstone_check" CHECK (("kind" = 'tombstone') = ("config" IS NULL))
);

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ResourceVersion_resource_type_resource_id_version_key" ON "LiteLLM_ResourceVersion"("resource_type", "resource_id", "version");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ResourceVersion_resource_type_resource_id_created_a_idx" ON "LiteLLM_ResourceVersion"("resource_type", "resource_id", "created_at");
