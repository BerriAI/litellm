SELECT to_jsonb(r) || jsonb_build_object(
    'details', r."details"::text,
    'checked_at', to_char(r."checked_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_HealthCheckTable" AS r
WHERE ($1::text IS NULL OR r."model_name" = $1) AND ($2::text IS NULL OR r."status" = $2)
ORDER BY r."checked_at" DESC LIMIT $3 OFFSET $4
