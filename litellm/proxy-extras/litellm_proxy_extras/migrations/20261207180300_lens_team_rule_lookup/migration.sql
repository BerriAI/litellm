CREATE INDEX CONCURRENTLY IF NOT EXISTS "Lens_team_rule_lookup_idx" ON "LiteLLM_TeamTable"
    ((CASE WHEN (CASE WHEN jsonb_typeof(metadata->'lens_collection_enabled')='boolean' THEN (metadata->'lens_collection_enabled')::boolean END) IS NULL THEN 0 ELSE 1 END), (lower(COALESCE(team_alias,team_id)) COLLATE "C"), team_id);
