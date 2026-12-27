UPDATE "LiteLLM_Alert" AS r
SET "status" = $2,
    "updated_by" = $3,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'window_start', to_char(r."window_start", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'window_end', to_char(r."window_end", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'evidence', r."evidence"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
