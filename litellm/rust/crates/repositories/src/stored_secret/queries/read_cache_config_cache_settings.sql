SELECT jsonb_build_object('id', "id", 'cache_settings', "cache_settings") AS "row!: crate::RawJson"
FROM "LiteLLM_CacheConfig"
WHERE "cache_settings" IS NOT NULL
