CREATE TEMPORARY TABLE discovery_observed (
    external_id text PRIMARY KEY,
    name text NOT NULL,
    version text
) ON COMMIT DROP
