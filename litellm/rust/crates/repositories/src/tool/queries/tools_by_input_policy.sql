SELECT to_jsonb(r) || jsonb_build_object(
    'assignments', r."assignments"::text,
    'last_used_at', to_char(r."last_used_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_ToolTable" AS r
WHERE ($1::text IS NULL OR r.input_policy = $1)
ORDER BY r.created_at DESC
