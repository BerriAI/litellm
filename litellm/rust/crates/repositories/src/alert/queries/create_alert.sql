INSERT INTO "LiteLLM_Alert" AS r ("type", "resource_type", "resource_id", "window_start", "window_end", "evidence", "detection_key", "updated_at")
SELECT v."type",
        v."resource_type",
        v."resource_id",
        v."window_start",
        v."window_end",
        ($1::jsonb ->> 'evidence')::jsonb,
        v."detection_key",
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_Alert", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'window_start', to_char(r."window_start", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'window_end', to_char(r."window_end", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'evidence', r."evidence"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
