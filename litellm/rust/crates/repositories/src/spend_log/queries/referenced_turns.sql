SELECT to_jsonb(result) || jsonb_build_object('startTime', to_char(result."startTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'endTime', to_char(result."endTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'completionStartTime', to_char(result."completionStartTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'created_at', to_char(result."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'updated_at', to_char(result."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT *
FROM "LiteLLM_SpendLogs"
WHERE request_id = ANY($1::text[])
) AS result
