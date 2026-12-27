SELECT to_jsonb(result) || jsonb_build_object('started_at', to_char(result."started_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'ended_at', to_char(result."ended_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT request_id, "startTime" AS started_at, "endTime" AS ended_at, "user" AS user_id, team_id,
       COALESCE(status, 'success') AS status,
       metadata->'mcp_tool_call_metadata'->>'name' AS tool, metadata->'mcp_tool_call_metadata'->>'mcp_server_name' AS server_name, metadata->'mcp_tool_call_metadata'->>'mcp_server_id' AS server_id,
       metadata->'error_information'->>'error_code' AS error_code, metadata->'error_information'->>'error_message' AS error_message
FROM "LiteLLM_SpendLogs"
WHERE call_type = 'call_mcp_tool'
  AND "startTime" >= ($1::text::timestamptz AT TIME ZONE 'UTC') AND "startTime" <= LEAST($2::text::timestamptz AT TIME ZONE 'UTC', $8::text::timestamptz AT TIME ZONE 'UTC')
  AND ($3::text IS NULL OR "user" = $3::text)
  AND ($4::text IS NULL OR team_id = $4::text)
  AND ($5::text IS NULL OR metadata->'mcp_tool_call_metadata'->>'mcp_server_id' IN ($5::text, $11::text)
       OR metadata->'mcp_tool_call_metadata'->>'mcp_server_name' IN ($5::text, $12::text, $13::text))
  AND ($6::text IS NULL OR metadata->'mcp_tool_call_metadata'->>'name' = $6::text)
  AND ($7::text IS NULL OR COALESCE(status, 'success') = $7::text)
  AND ($8::text IS NULL OR ("startTime", request_id) < ($8::timestamptz AT TIME ZONE 'UTC', $9::text))
ORDER BY "startTime" DESC, request_id DESC
LIMIT $10::int
) AS result
