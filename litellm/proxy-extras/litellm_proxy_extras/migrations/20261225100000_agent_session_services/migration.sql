SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_ObjectPermissionTable" ADD COLUMN IF NOT EXISTS "services" TEXT[] DEFAULT ARRAY[]::TEXT[];

ALTER TABLE "LiteLLM_AccessGroupTable" ADD COLUMN IF NOT EXISTS "access_service_names" TEXT[] DEFAULT ARRAY[]::TEXT[];

ALTER TABLE "LiteLLM_AgentSession" ADD COLUMN IF NOT EXISTS "requested_services" TEXT[] DEFAULT ARRAY[]::TEXT[];

CREATE TABLE IF NOT EXISTS "LiteLLM_ServiceTable" (
    "service_id" TEXT NOT NULL,
    "name" TEXT NOT NULL,
    "type" TEXT NOT NULL,
    "settings" JSONB NOT NULL,
    "source" TEXT NOT NULL,
    "auth" JSONB NOT NULL,
    "how_to_use" TEXT NOT NULL DEFAULT '',
    "enabled" BOOLEAN NOT NULL DEFAULT true,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "created_by" TEXT,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_by" TEXT,

    CONSTRAINT "LiteLLM_ServiceTable_pkey" PRIMARY KEY ("service_id")
);

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ServiceTable_name_key" ON "LiteLLM_ServiceTable"("name");
