SET LOCAL lock_timeout = '1s';
SELECT pg_advisory_xact_lock(56290311);
DO $$
BEGIN
    IF current_setting('server_version_num')::int < 130000 THEN
        RAISE EXCEPTION 'Discovery requires PostgreSQL 13 or newer';
    END IF;
    IF to_regnamespace('discovery_retained') IS NOT NULL THEN
        RAISE EXCEPTION 'Restore the retained discovery inventory first';
    END IF;
    IF to_regnamespace('discovery') IS NULL THEN
        CREATE SCHEMA discovery;
        COMMENT ON SCHEMA discovery IS 'LiteLLM agent inventory v1';
    ELSIF obj_description(to_regnamespace('discovery'), 'pg_namespace')
          IS DISTINCT FROM 'LiteLLM agent inventory v1' THEN
        RAISE EXCEPTION 'Discovery requires a dedicated empty namespace';
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS discovery.installation (
    id uuid PRIMARY KEY,
    revision bigint NOT NULL CHECK (revision > 0)
);

CREATE TABLE IF NOT EXISTS discovery.source (
    name text PRIMARY KEY,
    definition jsonb NOT NULL,
    managed boolean NOT NULL,
    due timestamptz NOT NULL DEFAULT now(),
    lease_until timestamptz,
    epoch bigint NOT NULL DEFAULT 0,
    scan uuid,
    active_scan uuid,
    continuation text,
    seen text[] NOT NULL DEFAULT '{}',
    pages integer NOT NULL DEFAULT 0,
    failures integer NOT NULL DEFAULT 0,
    last_error text,
    published_at timestamptz
);

ALTER TABLE discovery.source ADD COLUMN IF NOT EXISTS retry_until timestamptz;

CREATE INDEX IF NOT EXISTS discovery_due ON discovery.source(due, name)
    WHERE definition->>'enabled' = 'true';

CREATE TABLE IF NOT EXISTS discovery.run (
    id uuid PRIMARY KEY,
    source text NOT NULL REFERENCES discovery.source ON DELETE CASCADE,
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    status text NOT NULL DEFAULT 'running',
    error text,
    pages integer NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS discovery_history ON discovery.run(source, started_at DESC);

CREATE TABLE IF NOT EXISTS discovery.agent (
    scan uuid NOT NULL REFERENCES discovery.run ON DELETE CASCADE,
    external_id text NOT NULL,
    name text NOT NULL,
    version text,
    PRIMARY KEY (scan, external_id)
);

ALTER TABLE discovery.source ADD COLUMN IF NOT EXISTS installation uuid;
ALTER TABLE discovery.source ADD COLUMN IF NOT EXISTS revision bigint NOT NULL DEFAULT 0;
ALTER TABLE discovery.source ADD COLUMN IF NOT EXISTS retired boolean NOT NULL DEFAULT false;

CREATE TABLE IF NOT EXISTS discovery.lifecycle (
    source text NOT NULL REFERENCES discovery.source,
    installation uuid NOT NULL,
    revision bigint NOT NULL,
    retired boolean NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (source, revision)
);

CREATE SEQUENCE IF NOT EXISTS discovery.manual_revision;

CREATE TABLE IF NOT EXISTS discovery.worker_progress (
    worker_group text PRIMARY KEY,
    completed_at timestamptz NOT NULL
);

CREATE TABLE IF NOT EXISTS discovery.publication (
    singleton boolean PRIMARY KEY CHECK (singleton),
    generation uuid NOT NULL DEFAULT gen_random_uuid()
);
INSERT INTO discovery.publication(singleton) VALUES (true) ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS discovery.cooldown (
    scope jsonb PRIMARY KEY,
    deadline timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS discovery_cooldown_expiry ON discovery.cooldown(deadline);

CREATE OR REPLACE FUNCTION discovery.scope_key(definition jsonb)
RETURNS jsonb LANGUAGE sql IMMUTABLE STRICT AS $$
    SELECT jsonb_build_array(
        definition->>'provider', definition->>'region',
        lower(definition->>'account'), lower(definition->>'project'),
        split_part(definition->>'role_arn', ':', 5)
    )
$$;

ALTER TABLE discovery.source ADD COLUMN IF NOT EXISTS needs_refresh boolean NOT NULL DEFAULT true;
ALTER TABLE discovery.source ADD COLUMN IF NOT EXISTS config_revision bigint;

CREATE OR REPLACE FUNCTION discovery.change_generation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    UPDATE discovery.publication SET generation = gen_random_uuid();
    RETURN NULL;
END
$$;

DROP TRIGGER IF EXISTS discovery_sources_changed ON discovery.source;
CREATE TRIGGER discovery_sources_changed
AFTER INSERT OR DELETE OR UPDATE OF definition, retired, revision, needs_refresh,
    active_scan, published_at, pages, due, last_error, failures ON discovery.source
FOR EACH ROW EXECUTE FUNCTION discovery.change_generation();

ALTER TABLE discovery.publication ADD COLUMN IF NOT EXISTS resources uuid NOT NULL DEFAULT gen_random_uuid();

CREATE OR REPLACE FUNCTION discovery.change_resources()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'UPDATE' AND
       (NEW.definition, NEW.retired, NEW.revision, NEW.needs_refresh, NEW.active_scan, NEW.published_at)
       IS NOT DISTINCT FROM
       (OLD.definition, OLD.retired, OLD.revision, OLD.needs_refresh, OLD.active_scan, OLD.published_at) THEN
        RETURN NULL;
    END IF;
    UPDATE discovery.publication SET resources = gen_random_uuid();
    RETURN NULL;
END
$$;

DROP TRIGGER IF EXISTS discovery_resources_changed ON discovery.source;
CREATE TRIGGER discovery_resources_changed
AFTER INSERT OR DELETE OR UPDATE OF definition, retired, revision, needs_refresh, active_scan, published_at
ON discovery.source FOR EACH ROW EXECUTE FUNCTION discovery.change_resources();
