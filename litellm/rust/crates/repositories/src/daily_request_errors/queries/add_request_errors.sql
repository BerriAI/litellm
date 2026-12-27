INSERT INTO "LiteLLM_DailyRequestErrors" AS r
    (date, api_key, team_id, user_id, model_group, status_code, failed_requests, updated_at)
SELECT date, api_key, team_id, user_id, model_group, status_code, failed_requests, NOW() AT TIME ZONE 'UTC'
FROM jsonb_to_recordset($1) AS x(
    date text, api_key text, team_id text, user_id text, model_group text, status_code int, failed_requests bigint
)
ORDER BY date, api_key, team_id, user_id, model_group, status_code
ON CONFLICT (date, api_key, team_id, user_id, model_group, status_code) DO UPDATE SET
    failed_requests = r.failed_requests + EXCLUDED.failed_requests,
    updated_at = EXCLUDED.updated_at
