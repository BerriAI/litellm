SELECT to_jsonb(r) || jsonb_build_object(
    'window_start', to_char(r."window_start", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'window_end', to_char(r."window_end", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'evidence', r."evidence"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_Alert" AS r
WHERE r."status" = $1 AND ($2::bigint IS NULL OR r."id" < $2)
    AND ($3::text[] IS NULL OR r."type" = ANY($3))
ORDER BY r."id" DESC
LIMIT $4
