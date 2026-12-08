CREATE INDEX CONCURRENTLY IF NOT EXISTS "Lens_key_rule_lookup_idx" ON "LiteLLM_VerificationToken"
    ((CASE WHEN (CASE WHEN jsonb_typeof(metadata->'lens_collection_enabled')='boolean' THEN (metadata->'lens_collection_enabled')::boolean END) IS NULL THEN 0 ELSE 1 END), (lower(COALESCE(key_alias,key_name,'Unnamed key')) COLLATE "C"), token);
