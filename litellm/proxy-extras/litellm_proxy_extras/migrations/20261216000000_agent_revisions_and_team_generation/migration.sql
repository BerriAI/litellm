SET LOCAL lock_timeout = '10s';

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_attribute
        WHERE attrelid = '"LiteLLM_TeamTable"'::regclass
          AND attname = 'team_generation'
          AND NOT attisdropped
    ) THEN
        ALTER TABLE "LiteLLM_TeamTable" ADD COLUMN IF NOT EXISTS "team_generation" BIGSERIAL NOT NULL;
    END IF;
END
$$;

CREATE OR REPLACE FUNCTION litellm_team_generation_immutable() RETURNS trigger AS $$
BEGIN
    IF NEW."team_generation" IS DISTINCT FROM OLD."team_generation" THEN
        RAISE EXCEPTION 'team_generation is immutable';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS litellm_team_generation_immutable_trg ON "LiteLLM_TeamTable";
CREATE TRIGGER litellm_team_generation_immutable_trg
    BEFORE UPDATE ON "LiteLLM_TeamTable"
    FOR EACH ROW EXECUTE PROCEDURE litellm_team_generation_immutable();

ALTER TABLE "LiteLLM_AgentsTable" ADD COLUMN IF NOT EXISTS "version" INTEGER NOT NULL DEFAULT 0;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'agent_version_nonnegative'
          AND conrelid = '"LiteLLM_AgentsTable"'::regclass
    ) THEN
        ALTER TABLE "LiteLLM_AgentsTable"
            ADD CONSTRAINT "agent_version_nonnegative" CHECK ("version" >= 0) NOT VALID;
    END IF;
END $$;
ALTER TABLE "LiteLLM_AgentsTable" VALIDATE CONSTRAINT "agent_version_nonnegative";

CREATE TABLE IF NOT EXISTS "LiteLLM_AgentRevision" (
    "id" TEXT NOT NULL,
    "resource_type" TEXT NOT NULL DEFAULT 'agent',
    "resource_id" TEXT NOT NULL,
    "team_id" TEXT,
    "team_generation" BIGINT,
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
        resource_type = 'agent'
        AND btrim(resource_id, U&'\0009\000A\000B\000C\000D\001C\001D\001E\001F\0020\0085\00A0\1680\2000\2001\2002\2003\2004\2005\2006\2007\2008\2009\200A\2028\2029\202F\205F\3000') <> ''
        AND btrim(id, U&'\0009\000A\000B\000C\000D\001C\001D\001E\001F\0020\0085\00A0\1680\2000\2001\2002\2003\2004\2005\2006\2007\2008\2009\200A\2028\2029\202F\205F\3000') <> ''
        AND btrim(created_by, U&'\0009\000A\000B\000C\000D\001C\001D\001E\001F\0020\0085\00A0\1680\2000\2001\2002\2003\2004\2005\2006\2007\2008\2009\200A\2028\2029\202F\205F\3000') <> ''
        AND btrim(decided_by, U&'\0009\000A\000B\000C\000D\001C\001D\001E\001F\0020\0085\00A0\1680\2000\2001\2002\2003\2004\2005\2006\2007\2008\2009\200A\2028\2029\202F\205F\3000') <> ''
        AND btrim(team_id, U&'\0009\000A\000B\000C\000D\001C\001D\001E\001F\0020\0085\00A0\1680\2000\2001\2002\2003\2004\2005\2006\2007\2008\2009\200A\2028\2029\202F\205F\3000') <> ''
        AND team_generation > 0
        AND decided_at >= created_at
        AND (config IS NULL) = (kind = 'delete')
        AND btrim(config, U&'\0009\000A\000B\000C\000D\001C\001D\001E\001F\0020\0085\00A0\1680\2000\2001\2002\2003\2004\2005\2006\2007\2008\2009\200A\2028\2029\202F\205F\3000') <> ''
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
        AND (status <> 'rejected' OR (note IS NOT NULL AND btrim(note, U&'\0009\000A\000B\000C\000D\001C\001D\001E\001F\0020\0085\00A0\1680\2000\2001\2002\2003\2004\2005\2006\2007\2008\2009\200A\2028\2029\202F\205F\3000') <> ''))
    ),
    CONSTRAINT "revision_actor" CHECK (
        CASE WHEN kind IN ('proposal_create', 'proposal_edit') THEN
            team_id IS NOT NULL AND team_generation IS NOT NULL
            AND (status = 'proposed' OR (status = 'withdrawn') = (created_by = decided_by))
        WHEN kind = 'baseline' THEN
            team_id IS NULL AND team_generation IS NULL
            AND status = 'deployed' AND decided_by = 'system:legacy-capture' AND note IS NULL
        ELSE
            kind IN ('admin_create', 'admin_edit', 'delete', 'rollback')
            AND team_id IS NULL AND team_generation IS NULL
            AND status = 'deployed' AND created_by = decided_by AND note IS NULL
        END
    ),
    CONSTRAINT "LiteLLM_AgentRevision_pkey" PRIMARY KEY ("id")
);

CREATE INDEX IF NOT EXISTS "LiteLLM_VerificationToken_agent_id_idx" ON "LiteLLM_VerificationToken"("agent_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentsTable_object_permission_id_idx" ON "LiteLLM_AgentsTable"("object_permission_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_OrganizationTable_object_permission_id_idx" ON "LiteLLM_OrganizationTable"("object_permission_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_TeamTable_object_permission_id_idx" ON "LiteLLM_TeamTable"("object_permission_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_ProjectTable_object_permission_id_idx" ON "LiteLLM_ProjectTable"("object_permission_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_UserTable_object_permission_id_idx" ON "LiteLLM_UserTable"("object_permission_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_VerificationToken_object_permission_id_idx" ON "LiteLLM_VerificationToken"("object_permission_id");
CREATE INDEX IF NOT EXISTS "LiteLLM_EndUserTable_object_permission_id_idx" ON "LiteLLM_EndUserTable"("object_permission_id");

CREATE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_kind_created_at_id_idx" ON "LiteLLM_AgentRevision"("kind", "created_at", "id");
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_kind_status_created_at_id_idx" ON "LiteLLM_AgentRevision"("kind", "status", "created_at", "id");
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_kind_created_by_created_at_id_idx" ON "LiteLLM_AgentRevision"("kind", "created_by", "created_at", "id");
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_kind_created_by_status_created_at_id_idx" ON "LiteLLM_AgentRevision"("kind", "created_by", "status", "created_at", "id");
CREATE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_kind_resource_id_created_at_id_idx" ON "LiteLLM_AgentRevision"("kind", "resource_id", "created_at", "id");

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_AgentRevision_resource_type_resource_id_version_key" ON "LiteLLM_AgentRevision"("resource_type", "resource_id", "version");
