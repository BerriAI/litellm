CREATE SCHEMA IF NOT EXISTS discovery;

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

CREATE TABLE IF NOT EXISTS discovery.progress (
    singleton boolean PRIMARY KEY CHECK (singleton),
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
