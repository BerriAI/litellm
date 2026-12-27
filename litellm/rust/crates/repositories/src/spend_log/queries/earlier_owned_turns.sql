WITH result AS (
WITH matching_session AS (
    SELECT session_id, api_key, "user", team_id, "endTime"
    FROM "LiteLLM_SpendLogs"
    WHERE request_id = ANY($1::text[])
)
SELECT *
FROM "LiteLLM_SpendLogs" AS logs
WHERE logs.session_id IN (SELECT session_id FROM matching_session) AND
EXISTS (
    SELECT 1
    FROM matching_session
    WHERE matching_session.session_id = logs.session_id AND logs."endTime" < matching_session."endTime"
      AND (
          matching_session."user" = logs."user"
          OR (matching_session."user" IS NULL AND logs."user" IS NULL)
      )
      AND (
          matching_session.team_id = logs.team_id
          OR (matching_session.team_id IS NULL AND logs.team_id IS NULL)
      )
      AND (
          COALESCE(matching_session."user", '') <> ''
          OR COALESCE(matching_session.team_id, '') <> ''
          OR (
              COALESCE(matching_session.api_key, '') <> ''
              AND matching_session.api_key = logs.api_key
          )
      )
)

ORDER BY "endTime" ASC
)
SELECT to_jsonb(result) || jsonb_build_object('startTime', to_char(result."startTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'endTime', to_char(result."endTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'completionStartTime', to_char(result."completionStartTime", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'created_at', to_char(result."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'updated_at', to_char(result."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson" FROM result
