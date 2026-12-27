UPDATE "LiteLLM_CacheConfig"
SET "cache_settings" = $1::text::jsonb
WHERE "id" = $2 AND "cache_settings" = $3::text::jsonb
