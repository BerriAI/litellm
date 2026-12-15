SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_AgentsTable"
    ADD COLUMN "version" INTEGER NOT NULL DEFAULT 0,
    ADD CONSTRAINT "agent_version_nonnegative" CHECK ("version" >= 0) NOT VALID;

CREATE TABLE "LiteLLM_AgentRevision" (
    "id" TEXT NOT NULL,
    "resource_type" TEXT NOT NULL DEFAULT 'agent',
    "resource_id" TEXT NOT NULL,
    "team_id" TEXT,
    "team_generation" TEXT,
    "kind" TEXT NOT NULL,
    "made_from" INTEGER,
    "version" INTEGER,
    "restored_from" INTEGER,
    "status" TEXT NOT NULL,
    "created_by" TEXT NOT NULL,
    "created_at" TIMESTAMPTZ(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "decided_by" TEXT,
    "decided_at" TIMESTAMPTZ(3),
    "note" VARCHAR(2000),
    "config" TEXT,

    CONSTRAINT "revision_fields" CHECK (
        resource_type = 'agent' AND resource_id ~ '[^[:space:]]' AND id ~ '[^[:space:]]'
        AND created_by ~ '[^[:space:]]' AND decided_by ~ '[^[:space:]]'
        AND team_id ~ '[^[:space:]]' AND team_generation ~ '[^[:space:]]'
        AND decided_at >= created_at
        AND (config IS NULL) = (kind = 'delete') AND config ~ '[^[:space:]]'
    ),
    CONSTRAINT "revision_version" CHECK (
        (version IS NOT NULL) = (status = 'deployed')
        AND made_from >= 0 AND version >= 0
        AND CASE
            WHEN kind = 'baseline' THEN made_from IS NULL AND version = 0
            WHEN kind IN ('proposal_create', 'admin_create') THEN made_from IS NULL AND version = 1
            ELSE made_from IS NOT NULL AND version::bigint = made_from::bigint + 1
        END
    ),
    CONSTRAINT "revision_restore" CHECK (
        (restored_from IS NOT NULL) = (kind = 'rollback')
        AND restored_from >= 0 AND restored_from < made_from
    ),
    CONSTRAINT "revision_decision" CHECK (
        status IN ('proposed', 'withdrawn', 'rejected', 'deployed')
        AND (decided_by IS NULL) = (status = 'proposed')
        AND (decided_at IS NULL) = (status = 'proposed')
        AND (status IN ('deployed', 'rejected') OR note IS NULL)
        AND (status <> 'rejected' OR (note IS NOT NULL AND note ~ '[^[:space:]]'))
    ),
    CONSTRAINT "revision_actor" CHECK (
        CASE WHEN kind IN ('proposal_create', 'proposal_edit') THEN
            team_id IS NOT NULL AND team_generation IS NOT NULL
            AND (status = 'proposed' OR (status = 'withdrawn') = (created_by = decided_by))
        ELSE
            kind IN ('baseline', 'admin_create', 'admin_edit', 'delete', 'rollback')
            AND team_id IS NULL AND team_generation IS NULL
            AND status = 'deployed' AND created_by = decided_by AND note IS NULL
        END
    ),
    CONSTRAINT "LiteLLM_AgentRevision_pkey" PRIMARY KEY ("id")
);

CREATE INDEX "LiteLLM_AgentRevision_created_at_id_idx" ON "LiteLLM_AgentRevision"("created_at", "id");

CREATE INDEX "LiteLLM_AgentRevision_status_created_at_id_idx" ON "LiteLLM_AgentRevision"("status", "created_at", "id");

CREATE INDEX "LiteLLM_AgentRevision_created_by_created_at_id_idx" ON "LiteLLM_AgentRevision"("created_by", "created_at", "id");

CREATE INDEX "LiteLLM_AgentRevision_created_by_status_created_at_id_idx" ON "LiteLLM_AgentRevision"("created_by", "status", "created_at", "id");

CREATE UNIQUE INDEX "LiteLLM_AgentRevision_resource_type_resource_id_version_key" ON "LiteLLM_AgentRevision"("resource_type", "resource_id", "version");
