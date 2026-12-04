SET LOCAL lock_timeout = '10s';

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ConnectedAppGateway" (
    "singleton" BOOLEAN NOT NULL DEFAULT true,
    "instance_id" UUID NOT NULL,
    "issuer" TEXT,
    "resource" TEXT,
    "approved_config_digest" TEXT,
    "authorization_revision" BIGINT NOT NULL DEFAULT 0,
    "security_epoch" BIGINT NOT NULL DEFAULT 0,

    CONSTRAINT "LiteLLM_ConnectedAppGateway_pkey" PRIMARY KEY ("singleton")
);

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ConnectedAppClient" (
    "client_id" TEXT NOT NULL,
    "gateway_id" UUID NOT NULL,
    "installation_id" UUID NOT NULL,
    "redirect_uri" TEXT NOT NULL,
    "allowed_scopes" TEXT[],
    "allowed_team_ids" JSONB NOT NULL,
    "allow_personal_context" BOOLEAN NOT NULL DEFAULT false,
    "dpop_jwk" JSONB NOT NULL,
    "dpop_jkt" TEXT NOT NULL,
    "disabled_at" TIMESTAMPTZ,
    "created_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_ConnectedAppClient_pkey" PRIMARY KEY ("client_id")
);

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ConnectedAppClientKey" (
    "client_id" TEXT NOT NULL,
    "jkt" TEXT NOT NULL,
    "jwk" JSONB NOT NULL,
    "retires_at" TIMESTAMPTZ,

    CONSTRAINT "LiteLLM_ConnectedAppClientKey_pkey" PRIMARY KEY ("client_id","jkt")
);

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ConnectedAppSubject" (
    "user_id" TEXT NOT NULL,
    "subject_id" UUID NOT NULL,

    CONSTRAINT "LiteLLM_ConnectedAppSubject_pkey" PRIMARY KEY ("user_id")
);

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ConnectedAppTeam" (
    "team_id" TEXT NOT NULL,
    "incarnation_id" UUID NOT NULL,

    CONSTRAINT "LiteLLM_ConnectedAppTeam_pkey" PRIMARY KEY ("team_id")
);

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ConnectedAppCode" (
    "code_hash" BYTEA NOT NULL,
    "client_id" TEXT NOT NULL,
    "subject_id" UUID NOT NULL,
    "team_incarnation_id" UUID,
    "redirect_uri" TEXT NOT NULL,
    "issuer" TEXT NOT NULL,
    "resource" TEXT NOT NULL,
    "scopes" TEXT[],
    "dpop_jkt" TEXT NOT NULL,
    "pkce_challenge" TEXT NOT NULL,
    "security_epoch" BIGINT NOT NULL,
    "expires_at" TIMESTAMPTZ NOT NULL,
    "consumed_at" TIMESTAMPTZ,
    "invalidated_at" TIMESTAMPTZ,

    CONSTRAINT "LiteLLM_ConnectedAppCode_pkey" PRIMARY KEY ("code_hash")
);

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ConnectedAppGrant" (
    "grant_id" UUID NOT NULL,
    "client_id" TEXT NOT NULL,
    "subject_id" UUID NOT NULL,
    "team_incarnation_id" UUID,
    "issuer" TEXT NOT NULL,
    "resource" TEXT NOT NULL,
    "scopes" TEXT[],
    "dpop_jkt" TEXT NOT NULL,
    "security_epoch" BIGINT NOT NULL,
    "refresh_hash" BYTEA NOT NULL,
    "created_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "expires_at" TIMESTAMPTZ NOT NULL,
    "idle_expires_at" TIMESTAMPTZ NOT NULL,
    "revoked_at" TIMESTAMPTZ,

    CONSTRAINT "LiteLLM_ConnectedAppGrant_pkey" PRIMARY KEY ("grant_id")
);

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ConnectedAppAccessToken" (
    "token_hash" BYTEA NOT NULL,
    "grant_id" UUID NOT NULL,
    "expires_at" TIMESTAMPTZ NOT NULL,

    CONSTRAINT "LiteLLM_ConnectedAppAccessToken_pkey" PRIMARY KEY ("token_hash")
);

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ConnectedAppReplayClaim" (
    "gateway_id" UUID NOT NULL,
    "kind" TEXT NOT NULL,
    "key_or_client" TEXT NOT NULL,
    "jti_digest" BYTEA NOT NULL,
    "expires_at" TIMESTAMPTZ NOT NULL,

    CONSTRAINT "LiteLLM_ConnectedAppReplayClaim_pkey" PRIMARY KEY ("gateway_id","kind","key_or_client","jti_digest")
);

-- CreateTable
CREATE TABLE IF NOT EXISTS "LiteLLM_ConnectedAppAudit" (
    "event_id" BIGSERIAL NOT NULL,
    "action" TEXT NOT NULL,
    "actor_id" TEXT,
    "client_id" TEXT,
    "subject_id" UUID,
    "team_incarnation_id" UUID,
    "grant_id" UUID,
    "result" TEXT NOT NULL DEFAULT 'success',
    "occurred_at" TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "LiteLLM_ConnectedAppAudit_pkey" PRIMARY KEY ("event_id")
);

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppGateway_instance_id_key" ON "LiteLLM_ConnectedAppGateway"("instance_id");

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppClient_installation_id_key" ON "LiteLLM_ConnectedAppClient"("installation_id");

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppSubject_subject_id_key" ON "LiteLLM_ConnectedAppSubject"("subject_id");

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppTeam_incarnation_id_key" ON "LiteLLM_ConnectedAppTeam"("incarnation_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppCode_client_id_idx" ON "LiteLLM_ConnectedAppCode"("client_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppCode_subject_id_team_incarnation_id_idx" ON "LiteLLM_ConnectedAppCode"("subject_id", "team_incarnation_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppCode_team_incarnation_id_idx" ON "LiteLLM_ConnectedAppCode"("team_incarnation_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppCode_expires_at_idx" ON "LiteLLM_ConnectedAppCode"("expires_at");

-- CreateIndex
CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppGrant_refresh_hash_key" ON "LiteLLM_ConnectedAppGrant"("refresh_hash");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppGrant_client_id_idx" ON "LiteLLM_ConnectedAppGrant"("client_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppGrant_subject_id_team_incarnation_id_idx" ON "LiteLLM_ConnectedAppGrant"("subject_id", "team_incarnation_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppGrant_team_incarnation_id_idx" ON "LiteLLM_ConnectedAppGrant"("team_incarnation_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppGrant_expires_at_idx" ON "LiteLLM_ConnectedAppGrant"("expires_at");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppAccessToken_grant_id_idx" ON "LiteLLM_ConnectedAppAccessToken"("grant_id");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppAccessToken_expires_at_idx" ON "LiteLLM_ConnectedAppAccessToken"("expires_at");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppReplayClaim_expires_at_idx" ON "LiteLLM_ConnectedAppReplayClaim"("expires_at");

-- CreateIndex
CREATE INDEX IF NOT EXISTS "LiteLLM_ConnectedAppAudit_occurred_at_idx" ON "LiteLLM_ConnectedAppAudit"("occurred_at");

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppClient"'::regclass AND conname = 'LiteLLM_ConnectedAppClient_gateway_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppClient" ADD CONSTRAINT "LiteLLM_ConnectedAppClient_gateway_id_fkey" FOREIGN KEY ("gateway_id") REFERENCES "LiteLLM_ConnectedAppGateway"("instance_id") ON DELETE RESTRICT ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppClientKey"'::regclass AND conname = 'LiteLLM_ConnectedAppClientKey_client_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppClientKey" ADD CONSTRAINT "LiteLLM_ConnectedAppClientKey_client_id_fkey" FOREIGN KEY ("client_id") REFERENCES "LiteLLM_ConnectedAppClient"("client_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppSubject"'::regclass AND conname = 'LiteLLM_ConnectedAppSubject_user_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppSubject" ADD CONSTRAINT "LiteLLM_ConnectedAppSubject_user_id_fkey" FOREIGN KEY ("user_id") REFERENCES "LiteLLM_UserTable"("user_id") ON DELETE CASCADE ON UPDATE RESTRICT;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppTeam"'::regclass AND conname = 'LiteLLM_ConnectedAppTeam_team_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppTeam" ADD CONSTRAINT "LiteLLM_ConnectedAppTeam_team_id_fkey" FOREIGN KEY ("team_id") REFERENCES "LiteLLM_TeamTable"("team_id") ON DELETE CASCADE ON UPDATE RESTRICT;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppCode"'::regclass AND conname = 'LiteLLM_ConnectedAppCode_client_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppCode" ADD CONSTRAINT "LiteLLM_ConnectedAppCode_client_id_fkey" FOREIGN KEY ("client_id") REFERENCES "LiteLLM_ConnectedAppClient"("client_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppCode"'::regclass AND conname = 'LiteLLM_ConnectedAppCode_subject_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppCode" ADD CONSTRAINT "LiteLLM_ConnectedAppCode_subject_id_fkey" FOREIGN KEY ("subject_id") REFERENCES "LiteLLM_ConnectedAppSubject"("subject_id") ON DELETE CASCADE ON UPDATE RESTRICT;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppCode"'::regclass AND conname = 'LiteLLM_ConnectedAppCode_team_incarnation_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppCode" ADD CONSTRAINT "LiteLLM_ConnectedAppCode_team_incarnation_id_fkey" FOREIGN KEY ("team_incarnation_id") REFERENCES "LiteLLM_ConnectedAppTeam"("incarnation_id") ON DELETE CASCADE ON UPDATE RESTRICT;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppGrant"'::regclass AND conname = 'LiteLLM_ConnectedAppGrant_client_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppGrant" ADD CONSTRAINT "LiteLLM_ConnectedAppGrant_client_id_fkey" FOREIGN KEY ("client_id") REFERENCES "LiteLLM_ConnectedAppClient"("client_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppGrant"'::regclass AND conname = 'LiteLLM_ConnectedAppGrant_subject_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppGrant" ADD CONSTRAINT "LiteLLM_ConnectedAppGrant_subject_id_fkey" FOREIGN KEY ("subject_id") REFERENCES "LiteLLM_ConnectedAppSubject"("subject_id") ON DELETE CASCADE ON UPDATE RESTRICT;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppGrant"'::regclass AND conname = 'LiteLLM_ConnectedAppGrant_team_incarnation_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppGrant" ADD CONSTRAINT "LiteLLM_ConnectedAppGrant_team_incarnation_id_fkey" FOREIGN KEY ("team_incarnation_id") REFERENCES "LiteLLM_ConnectedAppTeam"("incarnation_id") ON DELETE CASCADE ON UPDATE RESTRICT;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppAccessToken"'::regclass AND conname = 'LiteLLM_ConnectedAppAccessToken_grant_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppAccessToken" ADD CONSTRAINT "LiteLLM_ConnectedAppAccessToken_grant_id_fkey" FOREIGN KEY ("grant_id") REFERENCES "LiteLLM_ConnectedAppGrant"("grant_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

-- AddForeignKey
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppReplayClaim"'::regclass AND conname = 'LiteLLM_ConnectedAppReplayClaim_gateway_id_fkey') THEN
        ALTER TABLE "LiteLLM_ConnectedAppReplayClaim" ADD CONSTRAINT "LiteLLM_ConnectedAppReplayClaim_gateway_id_fkey" FOREIGN KEY ("gateway_id") REFERENCES "LiteLLM_ConnectedAppGateway"("instance_id") ON DELETE CASCADE ON UPDATE CASCADE;
    END IF;
END $$;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppGateway"'::regclass AND conname = 'LiteLLM_ConnectedAppGateway_singleton_check') THEN
        ALTER TABLE "LiteLLM_ConnectedAppGateway" ADD CONSTRAINT "LiteLLM_ConnectedAppGateway_singleton_check" CHECK (singleton);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppClient"'::regclass AND conname = 'LiteLLM_ConnectedAppClient_client_id_check') THEN
        ALTER TABLE "LiteLLM_ConnectedAppClient" ADD CONSTRAINT "LiteLLM_ConnectedAppClient_client_id_check" CHECK (client_id ~ '^llmca_client_[A-Za-z0-9_-]{43}$');
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppClient"'::regclass AND conname = 'LiteLLM_ConnectedAppClient_allowed_scopes_check') THEN
        ALTER TABLE "LiteLLM_ConnectedAppClient" ADD CONSTRAINT "LiteLLM_ConnectedAppClient_allowed_scopes_check" CHECK (allowed_scopes IS NOT NULL AND cardinality(allowed_scopes) > 0);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppClient"'::regclass AND conname = 'LiteLLM_ConnectedAppClient_allowed_team_ids_check') THEN
        ALTER TABLE "LiteLLM_ConnectedAppClient" ADD CONSTRAINT "LiteLLM_ConnectedAppClient_allowed_team_ids_check" CHECK (jsonb_typeof(allowed_team_ids) IN ('array', 'null'));
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppCode"'::regclass AND conname = 'LiteLLM_ConnectedAppCode_code_hash_check') THEN
        ALTER TABLE "LiteLLM_ConnectedAppCode" ADD CONSTRAINT "LiteLLM_ConnectedAppCode_code_hash_check" CHECK (octet_length(code_hash) = 32);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppGrant"'::regclass AND conname = 'LiteLLM_ConnectedAppGrant_refresh_hash_check') THEN
        ALTER TABLE "LiteLLM_ConnectedAppGrant" ADD CONSTRAINT "LiteLLM_ConnectedAppGrant_refresh_hash_check" CHECK (octet_length(refresh_hash) = 32);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppGrant"'::regclass AND conname = 'LiteLLM_ConnectedAppGrant_check') THEN
        ALTER TABLE "LiteLLM_ConnectedAppGrant" ADD CONSTRAINT "LiteLLM_ConnectedAppGrant_check" CHECK (idle_expires_at <= expires_at AND expires_at <= created_at + interval '12 hours');
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppAccessToken"'::regclass AND conname = 'LiteLLM_ConnectedAppAccessToken_token_hash_check') THEN
        ALTER TABLE "LiteLLM_ConnectedAppAccessToken" ADD CONSTRAINT "LiteLLM_ConnectedAppAccessToken_token_hash_check" CHECK (octet_length(token_hash) = 32);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '"LiteLLM_ConnectedAppReplayClaim"'::regclass AND conname = 'LiteLLM_ConnectedAppReplayClaim_check') THEN
        ALTER TABLE "LiteLLM_ConnectedAppReplayClaim" ADD CONSTRAINT "LiteLLM_ConnectedAppReplayClaim_check" CHECK (kind IN ('dpop', 'client_assertion') AND octet_length(jti_digest) = 32);
    END IF;
END $$;

CREATE OR REPLACE FUNCTION connected_app_roster_member(roster jsonb, member_id text) RETURNS boolean
LANGUAGE sql IMMUTABLE STRICT SET search_path FROM CURRENT AS $$
    SELECT count(*) = 1 AND coalesce(bool_and(entry->>'role' IN ('admin', 'user')
        AND jsonb_typeof(entry->'role') = 'string'), false)
    FROM jsonb_array_elements(CASE WHEN jsonb_typeof(roster) = 'array' THEN roster ELSE '[]'::jsonb END) entry
    WHERE jsonb_typeof(entry->'user_id') = 'string' AND entry->>'user_id' = member_id;
$$;

CREATE OR REPLACE FUNCTION connected_app_bump_revision() RETURNS boolean
LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
BEGIN
    -- data-migration-ok: Runtime trigger only; updates the singleton revision row.
    UPDATE "LiteLLM_ConnectedAppGateway" SET authorization_revision = authorization_revision + 1 WHERE singleton;
    RETURN FOUND;
END;
$$;

CREATE OR REPLACE FUNCTION connected_app_revoke_membership(member_id text, selected_team text) RETURNS void
LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
DECLARE
    member_subject uuid;
    team_incarnation uuid;
BEGIN
    SELECT subject_id INTO member_subject FROM "LiteLLM_ConnectedAppSubject" WHERE user_id = member_id;
    SELECT incarnation_id INTO team_incarnation FROM "LiteLLM_ConnectedAppTeam" WHERE team_id = selected_team;
    IF member_subject IS NULL OR team_incarnation IS NULL THEN
        RETURN;
    END IF;
    -- data-migration-ok: Runtime trigger only; indexed by subject and team incarnation.
    UPDATE "LiteLLM_ConnectedAppCode" SET invalidated_at = statement_timestamp()
        WHERE subject_id = member_subject AND team_incarnation_id = team_incarnation AND invalidated_at IS NULL;
    -- data-migration-ok: Runtime trigger only; indexed by subject and team incarnation.
    UPDATE "LiteLLM_ConnectedAppGrant" SET revoked_at = statement_timestamp()
        WHERE subject_id = member_subject AND team_incarnation_id = team_incarnation AND revoked_at IS NULL;
END;
$$;

CREATE OR REPLACE FUNCTION connected_app_user_teams_changed() RETURNS trigger
LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
DECLARE
    removed_team text;
BEGIN
    IF ARRAY(SELECT DISTINCT unnest(OLD.teams) ORDER BY 1)
        IS DISTINCT FROM ARRAY(SELECT DISTINCT unnest(NEW.teams) ORDER BY 1)
        AND connected_app_bump_revision() THEN
        FOR removed_team IN SELECT unnest(OLD.teams) EXCEPT SELECT unnest(NEW.teams) ORDER BY 1 LOOP
            PERFORM connected_app_revoke_membership(OLD.user_id, removed_team);
        END LOOP;
    END IF;
    RETURN NEW;
END;
$$;

CREATE OR REPLACE FUNCTION connected_app_team_roster_changed() RETURNS trigger
LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
DECLARE
    removed_user text;
BEGIN
    IF jsonb_typeof(OLD.members_with_roles) = 'array' AND jsonb_typeof(NEW.members_with_roles) = 'array' THEN
        IF NOT EXISTS (
            (SELECT value FROM jsonb_array_elements(OLD.members_with_roles)
                EXCEPT ALL SELECT value FROM jsonb_array_elements(NEW.members_with_roles))
            UNION ALL
            (SELECT value FROM jsonb_array_elements(NEW.members_with_roles)
                EXCEPT ALL SELECT value FROM jsonb_array_elements(OLD.members_with_roles))
        ) THEN
            RETURN NEW;
        END IF;
    END IF;
    IF NOT connected_app_bump_revision() THEN
        RETURN NEW;
    END IF;
    FOR removed_user IN
        SELECT DISTINCT entry->>'user_id'
        FROM jsonb_array_elements(CASE WHEN jsonb_typeof(OLD.members_with_roles) = 'array'
            THEN OLD.members_with_roles ELSE '[]'::jsonb END) entry
        WHERE jsonb_typeof(entry->'user_id') = 'string'
            AND connected_app_roster_member(NEW.members_with_roles, entry->>'user_id') IS NOT TRUE
        ORDER BY 1
    LOOP
        PERFORM connected_app_revoke_membership(removed_user, OLD.team_id);
    END LOOP;
    RETURN NEW;
END;
$$;

CREATE OR REPLACE FUNCTION connected_app_member_limits_changed() RETURNS trigger
LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
BEGIN
    IF connected_app_bump_revision() THEN
        IF TG_OP = 'DELETE' THEN
            PERFORM connected_app_revoke_membership(OLD.user_id, OLD.team_id);
        ELSIF TG_OP = 'UPDATE' AND (OLD.user_id, OLD.team_id) IS DISTINCT FROM (NEW.user_id, NEW.team_id) THEN
            PERFORM connected_app_revoke_membership(OLD.user_id, OLD.team_id);
        END IF;
    END IF;
    RETURN NULL;
END;
$$;

CREATE OR REPLACE FUNCTION connected_app_identity_deleted() RETURNS trigger
LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
BEGIN
    PERFORM connected_app_bump_revision();
    RETURN OLD;
END;
$$;

CREATE OR REPLACE FUNCTION connected_app_identity_tombstone() RETURNS trigger
LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
BEGIN
    IF TG_TABLE_NAME = 'LiteLLM_ConnectedAppSubject' THEN
        INSERT INTO "LiteLLM_ConnectedAppAudit" (action, subject_id) VALUES ('subject_deleted', OLD.subject_id);
    ELSE
        INSERT INTO "LiteLLM_ConnectedAppAudit" (action, team_incarnation_id) VALUES ('team_deleted', OLD.incarnation_id);
    END IF;
    RETURN OLD;
END;
$$;

CREATE OR REPLACE FUNCTION connected_app_identity_immutable() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'connected app identity cannot be modified' USING ERRCODE = 'check_violation';
END;
$$;

CREATE OR REPLACE FUNCTION connected_app_scim_activity_changed() RETURNS trigger
LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
DECLARE
    member_subject uuid;
BEGIN
    IF connected_app_bump_revision() AND NEW.metadata->'scim_active' = 'false'::jsonb THEN
        SELECT subject_id INTO member_subject FROM "LiteLLM_ConnectedAppSubject" WHERE user_id = OLD.user_id;
        -- data-migration-ok: Runtime trigger only; indexed by subject.
        UPDATE "LiteLLM_ConnectedAppCode" SET invalidated_at = statement_timestamp()
            WHERE subject_id = member_subject AND invalidated_at IS NULL;
        -- data-migration-ok: Runtime trigger only; indexed by subject.
        UPDATE "LiteLLM_ConnectedAppGrant" SET revoked_at = statement_timestamp()
            WHERE subject_id = member_subject AND revoked_at IS NULL;
    END IF;
    RETURN NEW;
END;
$$;

CREATE OR REPLACE TRIGGER connected_app_user_teams_changed AFTER UPDATE OF teams ON "LiteLLM_UserTable"
    FOR EACH ROW WHEN (OLD.teams IS DISTINCT FROM NEW.teams) EXECUTE FUNCTION connected_app_user_teams_changed();
CREATE OR REPLACE TRIGGER connected_app_scim_activity_changed AFTER UPDATE OF metadata ON "LiteLLM_UserTable"
    FOR EACH ROW WHEN (OLD.metadata->'scim_active' IS DISTINCT FROM NEW.metadata->'scim_active')
    EXECUTE FUNCTION connected_app_scim_activity_changed();
CREATE OR REPLACE TRIGGER connected_app_team_roster_changed AFTER UPDATE OF members_with_roles ON "LiteLLM_TeamTable"
    FOR EACH ROW WHEN (OLD.members_with_roles IS DISTINCT FROM NEW.members_with_roles)
    EXECUTE FUNCTION connected_app_team_roster_changed();
CREATE OR REPLACE TRIGGER connected_app_member_limits_insert_delete AFTER INSERT OR DELETE ON "LiteLLM_TeamMembership"
    FOR EACH ROW EXECUTE FUNCTION connected_app_member_limits_changed();
CREATE OR REPLACE TRIGGER connected_app_member_limits_update AFTER UPDATE OF user_id, team_id, budget_id ON "LiteLLM_TeamMembership"
    FOR EACH ROW WHEN ((OLD.user_id, OLD.team_id, OLD.budget_id) IS DISTINCT FROM (NEW.user_id, NEW.team_id, NEW.budget_id))
    EXECUTE FUNCTION connected_app_member_limits_changed();
CREATE OR REPLACE TRIGGER connected_app_user_identity_deleted BEFORE DELETE ON "LiteLLM_UserTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_identity_deleted();
CREATE OR REPLACE TRIGGER connected_app_team_identity_deleted BEFORE DELETE ON "LiteLLM_TeamTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_identity_deleted();
CREATE OR REPLACE TRIGGER connected_app_subject_tombstone BEFORE DELETE ON "LiteLLM_ConnectedAppSubject"
    FOR EACH ROW EXECUTE FUNCTION connected_app_identity_tombstone();
CREATE OR REPLACE TRIGGER connected_app_team_tombstone BEFORE DELETE ON "LiteLLM_ConnectedAppTeam"
    FOR EACH ROW EXECUTE FUNCTION connected_app_identity_tombstone();
CREATE OR REPLACE TRIGGER connected_app_subject_immutable BEFORE UPDATE ON "LiteLLM_ConnectedAppSubject"
    FOR EACH ROW WHEN (OLD IS DISTINCT FROM NEW) EXECUTE FUNCTION connected_app_identity_immutable();
CREATE OR REPLACE TRIGGER connected_app_team_immutable BEFORE UPDATE ON "LiteLLM_ConnectedAppTeam"
    FOR EACH ROW WHEN (OLD IS DISTINCT FROM NEW) EXECUTE FUNCTION connected_app_identity_immutable();
CREATE OR REPLACE TRIGGER connected_app_gateway_id_immutable BEFORE UPDATE OF instance_id ON "LiteLLM_ConnectedAppGateway"
    FOR EACH ROW WHEN (OLD.instance_id IS DISTINCT FROM NEW.instance_id) EXECUTE FUNCTION connected_app_identity_immutable();
