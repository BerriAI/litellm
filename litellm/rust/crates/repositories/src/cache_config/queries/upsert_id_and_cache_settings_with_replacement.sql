INSERT INTO "LiteLLM_CacheConfig" AS r ("id", "cache_settings", "updated_at")
VALUES ($1, $2, (now() AT TIME ZONE 'UTC'))
ON CONFLICT ("id") DO UPDATE
SET "cache_settings" = $3,
    "updated_at" = (now() AT TIME ZONE 'UTC')
RETURNING to_jsonb(r) || jsonb_build_object(
    'cache_settings', r."cache_settings"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
