SET LOCAL lock_timeout = '10s';

-- ALTER TABLE takes an exclusive lock even when IF NOT EXISTS skips the change.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT FROM pg_attribute WHERE attrelid = '"LiteLLM_AgentsTable"'::regclass
        AND attname = 'version' AND NOT attisdropped
    ) THEN
        ALTER TABLE "LiteLLM_AgentsTable" ADD COLUMN IF NOT EXISTS "version" INTEGER NOT NULL DEFAULT 0;
    END IF;

    -- Even IF NOT EXISTS requires CREATE on the schema when the table already exists.
    IF to_regclass(format('%I."LiteLLM_ResourceVersion"', current_schema())) IS NULL THEN
        CREATE TABLE IF NOT EXISTS "LiteLLM_ResourceVersion" (
            "id" TEXT NOT NULL,
            "resource_type" TEXT NOT NULL,
            "resource_id" TEXT NOT NULL,
            "config" JSONB,
            "made_from" INTEGER,
            "from_proposal" BOOLEAN NOT NULL DEFAULT false,
            "schema_version" INTEGER NOT NULL DEFAULT 1,
            "restored_from" INTEGER,
            "version" INTEGER,
            "status" TEXT NOT NULL,
            "team_id" TEXT,
            "review_team_id" TEXT REFERENCES "LiteLLM_TeamTable"("team_id") ON DELETE SET NULL ON UPDATE SET NULL,
            "created_by" TEXT NOT NULL,
            "decided_by" TEXT,
            "note" TEXT,
            "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
            "decided_at" TIMESTAMP(3),

            CONSTRAINT "LiteLLM_ResourceVersion_pkey" PRIMARY KEY ("id")
        );
    END IF;
END $$;

-- Prisma schema push creates the table without these CHECK constraints.
DO $$
DECLARE
    incompatible_check name;
BEGIN
    -- A ledgerless database can already have a different CHECK under a packaged name.
    -- VALIDATE CONSTRAINT would validate that expression instead of the required one.
    SELECT conname INTO incompatible_check
    FROM pg_constraint
    JOIN (VALUES
        ('LiteLLM_ResourceVersion_deployed_has_version',
         format($expr$((%I = 'deployed'::%s) = (%I IS NOT NULL))$expr$,
                'status', 'pg_catalog.text'::regtype, 'version')),
        ('LiteLLM_ResourceVersion_proposed_is_undecided',
         format($expr$(((%I = 'proposed'::%s) = (%I IS NULL)) AND ((%I = 'proposed'::%s) = (%I IS NULL)))$expr$,
                'status', 'pg_catalog.text'::regtype, 'decided_by',
                'status', 'pg_catalog.text'::regtype, 'decided_at'))
    ) AS expected(check_name, expression) ON conname = check_name
    WHERE conrelid = '"LiteLLM_ResourceVersion"'::regclass
      AND (contype <> 'c' OR pg_get_expr(conbin, conrelid) IS DISTINCT FROM expression);
    IF FOUND THEN
        RAISE EXCEPTION 'Incompatible resource version constraint: %', incompatible_check;
    END IF;

    IF (SELECT count(*) FROM pg_constraint
        WHERE conrelid = '"LiteLLM_ResourceVersion"'::regclass AND contype = 'c' AND convalidated
        AND conname IN ('LiteLLM_ResourceVersion_deployed_has_version', 'LiteLLM_ResourceVersion_proposed_is_undecided')
    ) = 2 THEN
        RETURN;
    END IF;

    BEGIN
        ALTER TABLE "LiteLLM_ResourceVersion"
        ADD CONSTRAINT "LiteLLM_ResourceVersion_deployed_has_version"
        CHECK (("status" = 'deployed') = ("version" IS NOT NULL));
    EXCEPTION WHEN duplicate_object THEN
        ALTER TABLE "LiteLLM_ResourceVersion" VALIDATE CONSTRAINT "LiteLLM_ResourceVersion_deployed_has_version";
    END;

    BEGIN
        ALTER TABLE "LiteLLM_ResourceVersion"
        ADD CONSTRAINT "LiteLLM_ResourceVersion_proposed_is_undecided"
        CHECK ((("status" = 'proposed') = ("decided_by" IS NULL)) AND (("status" = 'proposed') = ("decided_at" IS NULL)));
    EXCEPTION WHEN duplicate_object THEN
        ALTER TABLE "LiteLLM_ResourceVersion" VALIDATE CONSTRAINT "LiteLLM_ResourceVersion_proposed_is_undecided";
    END;
END $$;

DO $$
BEGIN
    IF to_regclass('"LiteLLM_ResourceVersion_status_created_at_id_idx"') IS NULL THEN
        CREATE INDEX IF NOT EXISTS "LiteLLM_ResourceVersion_status_created_at_id_idx" ON "LiteLLM_ResourceVersion"("status", "created_at", "id");
    END IF;
    IF to_regclass('"LiteLLM_ResourceVersion_review_team_id_idx"') IS NULL THEN
        CREATE INDEX IF NOT EXISTS "LiteLLM_ResourceVersion_review_team_id_idx" ON "LiteLLM_ResourceVersion"("review_team_id");
    END IF;
    IF to_regclass('"LiteLLM_ResourceVersion_created_by_created_at_idx"') IS NULL THEN
        CREATE INDEX IF NOT EXISTS "LiteLLM_ResourceVersion_created_by_created_at_idx" ON "LiteLLM_ResourceVersion"("created_by", "created_at");
    END IF;
    IF to_regclass('"LiteLLM_ResourceVersion_resource_type_resource_id_version_key"') IS NULL THEN
        CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ResourceVersion_resource_type_resource_id_version_key" ON "LiteLLM_ResourceVersion"("resource_type", "resource_id", "version");
    END IF;

    -- An older Prisma db push drops both versions and history. These dependencies block either DROP.
    IF to_regclass(format('%I."LiteLLM_ResourceVersion_storage_guard"', current_schema())) IS NOT NULL THEN
        RETURN;
    END IF;
    IF has_schema_privilege(current_schema(), 'CREATE') THEN
        CREATE VIEW "LiteLLM_ResourceVersion_storage_guard" AS
            SELECT version FROM "LiteLLM_AgentsTable" WHERE FALSE
            UNION ALL
            SELECT version FROM "LiteLLM_ResourceVersion" WHERE FALSE;
    ELSIF EXISTS (
        SELECT FROM pg_class
        WHERE oid IN ('"LiteLLM_AgentsTable"'::regclass, '"LiteLLM_ResourceVersion"'::regclass)
          AND pg_has_role(relowner, 'USAGE')
    ) THEN
        RAISE insufficient_privilege USING MESSAGE =
            'Run the migration with schema CREATE to install LiteLLM_ResourceVersion_storage_guard before startup';
    END IF;
END $$;
