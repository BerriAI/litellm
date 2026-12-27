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
WHERE ($1::timestamptz IS NULL OR "startTime" >= ($1 AT TIME ZONE 'UTC'))
  AND ($2::timestamptz IS NULL OR "startTime" <= ($2 AT TIME ZONE 'UTC'))
  AND ($3::text IS NULL OR api_key = $3)
  AND ($4::text IS NULL OR request_id = $4 OR litellm_call_id = $4)
  AND ($5::text IS NULL OR "user" = $5)
  AND ($6::text[] IS NULL OR organization_id = ANY($6))
ORDER BY "startTime" DESC LIMIT $7
