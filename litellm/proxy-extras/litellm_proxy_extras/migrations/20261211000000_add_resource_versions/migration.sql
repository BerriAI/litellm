SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_AgentsTable" ADD COLUMN IF NOT EXISTS "version" INTEGER NOT NULL DEFAULT 0;

CREATE TABLE IF NOT EXISTS "LiteLLM_ResourceVersion" (
    "id" TEXT NOT NULL,
    "resource_type" TEXT NOT NULL,
    "resource_id" TEXT NOT NULL,
    "config" JSONB,
    "made_from" INTEGER NOT NULL,
    "is_create" BOOLEAN NOT NULL DEFAULT false,
    "version" INTEGER,
    "status" TEXT NOT NULL,
    "team_id" TEXT,
    "created_by" TEXT NOT NULL,
    "decided_by" TEXT,
    "note" TEXT,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "decided_at" TIMESTAMP(3),

    CONSTRAINT "LiteLLM_ResourceVersion_pkey" PRIMARY KEY ("id"),
    CONSTRAINT "LiteLLM_ResourceVersion_deployed_has_version" CHECK (("status" = 'deployed') = ("version" IS NOT NULL)),
    CONSTRAINT "LiteLLM_ResourceVersion_proposed_is_undecided" CHECK (
        (("status" = 'proposed') = ("decided_by" IS NULL)) AND (("status" = 'proposed') = ("decided_at" IS NULL))
    )
);

CREATE INDEX IF NOT EXISTS "LiteLLM_ResourceVersion_status_resource_type_created_at_idx" ON "LiteLLM_ResourceVersion"("status", "resource_type", "created_at");

CREATE INDEX IF NOT EXISTS "LiteLLM_ResourceVersion_created_by_created_at_idx" ON "LiteLLM_ResourceVersion"("created_by", "created_at");

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ResourceVersion_resource_type_resource_id_version_key" ON "LiteLLM_ResourceVersion"("resource_type", "resource_id", "version");
