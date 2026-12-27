SELECT to_jsonb(r) || jsonb_build_object(
    'startTime', to_char(r."startTime", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'endTime', to_char(r."endTime", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'completionStartTime', to_char(r."completionStartTime", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'metadata', r."metadata"::text,
    'request_tags', r."request_tags"::text,
    'messages', r."messages"::text,
    'response', r."response"::text,
    'proxy_server_request', r."proxy_server_request"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_SpendLogs" AS r
WHERE NOT EXISTS (
    SELECT 1 FROM jsonb_each($1::jsonb) AS predicate(column_name, expected)
    WHERE (to_jsonb(r) -> predicate.column_name) IS DISTINCT FROM predicate.expected
)
