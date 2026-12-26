SET LOCAL lock_timeout = '10s';

-- A queued ACCESS EXCLUSIVE request blocks every new read of the table, so wait in short tries that let reads through.
DO $$
BEGIN
    FOR try IN 1..20 LOOP
        BEGIN
            SET LOCAL lock_timeout = '200ms';
            LOCK TABLE "LiteLLM_AgentsTable" IN ACCESS EXCLUSIVE MODE;
            EXIT;
        EXCEPTION WHEN lock_not_available THEN
            IF try = 20 THEN
                RAISE;
            END IF;
            PERFORM pg_sleep(0.3);
        END;
    END LOOP;
END $$;

SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_AgentsTable" ADD COLUMN IF NOT EXISTS "version" INTEGER NOT NULL DEFAULT 0;

CREATE TABLE IF NOT EXISTS "LiteLLM_AgentRevision" (
    "id" TEXT NOT NULL,
    "resource_type" TEXT NOT NULL DEFAULT 'agent',
    "resource_id" TEXT NOT NULL,
    "team_id" TEXT,
    "team_created_at" TIMESTAMPTZ(3),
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

    -- Every deployed row is one version above the one it was made from, starting at 0 for an agent older than history.
    CONSTRAINT "revision_version" CHECK (
        (version IS NOT NULL) = (status = 'deployed')
        AND CASE kind
            WHEN 'baseline' THEN made_from IS NULL AND version = 0
            WHEN 'admin_create' THEN made_from IS NULL AND version = 1
            WHEN 'proposal_create' THEN made_from IS NULL AND (version IS NULL OR version = 1)
            ELSE made_from IS NOT NULL AND made_from >= 0 AND (version IS NULL OR version - 1 = made_from)
        END
    ),
    CONSTRAINT "revision_restore" CHECK (
        (restored_from IS NOT NULL) = (kind = 'rollback')
        AND (restored_from IS NULL OR restored_from BETWEEN 0 AND made_from - 1)
    ),
    CONSTRAINT "revision_decision" CHECK (
        status IN ('proposed', 'withdrawn', 'rejected', 'deployed')
        AND (decided_by IS NULL) = (status = 'proposed')
        AND (decided_at IS NULL) = (status = 'proposed')
        AND (status <> 'rejected' OR note IS NOT NULL)
    ),
    -- Authors withdraw their own proposals and only someone else decides them. Other rows record a finished save.
    CONSTRAINT "revision_kind" CHECK (
        resource_type = 'agent'
        AND (config IS NULL) = (kind = 'delete')
        AND CASE WHEN kind IN ('proposal_create', 'proposal_edit') THEN
            team_id IS NOT NULL AND team_created_at IS NOT NULL
            AND (status = 'proposed' OR (status = 'withdrawn') = (created_by = decided_by))
        ELSE
            kind IN ('baseline', 'admin_create', 'admin_edit', 'delete', 'rollback')
            AND team_id IS NULL AND team_created_at IS NULL AND status = 'deployed' AND note IS NULL
            AND decided_by = CASE kind WHEN 'baseline' THEN 'system:legacy-capture' ELSE created_by END
        END
    ),
    CONSTRAINT "LiteLLM_AgentRevision_pkey" PRIMARY KEY ("id")
);

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_resource_type_resource_id_version_key" ON "LiteLLM_AgentRevision"("resource_type", "resource_id", "version");
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_kind_created_at_id_idx" ON "LiteLLM_AgentRevision"("kind", "created_at", "id");
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_kind_status_created_at_id_idx" ON "LiteLLM_AgentRevision"("kind", "status", "created_at", "id");
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_kind_created_by_created_at_id_idx" ON "LiteLLM_AgentRevision"("kind", "created_by", "created_at", "id");
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_kind_created_by_status_created_at_id_idx" ON "LiteLLM_AgentRevision"("kind", "created_by", "status", "created_at", "id");
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_kind_resource_id_created_at_id_idx" ON "LiteLLM_AgentRevision"("kind", "resource_id", "created_at", "id");
