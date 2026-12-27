SELECT to_jsonb(r) || jsonb_build_object(
    'embedding', COALESCE(to_jsonb(r."embedding"), '[]'::jsonb),
    'metadata', r."metadata"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_MemoryTable" AS r
WHERE r."scope" IS NULL AND ($1 OR r."user_id" = $2 OR r."team_id" = $3) AND r."key" = $4
ORDER BY r."updated_at" DESC LIMIT 1
