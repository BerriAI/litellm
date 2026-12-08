CREATE INDEX CONCURRENTLY IF NOT EXISTS "Lens_legacy_key_exclusions_idx" ON "LiteLLM_VerificationToken" (token)
    WHERE metadata->'lens_enabled'='false'::jsonb AND NOT (metadata ? 'lens_collection_enabled');
