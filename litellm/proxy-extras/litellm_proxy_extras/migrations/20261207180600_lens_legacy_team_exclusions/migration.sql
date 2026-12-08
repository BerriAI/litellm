CREATE INDEX CONCURRENTLY IF NOT EXISTS "Lens_legacy_team_exclusions_idx" ON "LiteLLM_TeamTable" (team_id)
    WHERE metadata->'lens_enabled'='false'::jsonb AND NOT (metadata ? 'lens_collection_enabled');
