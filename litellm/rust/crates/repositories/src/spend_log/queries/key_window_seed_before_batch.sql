SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT COALESCE(SUM(spend), 0.0) AS total, COALESCE(SUM(spend) FILTER (WHERE EXISTS (SELECT 1 FROM "LiteLLM_SpendLogDelivery" delivery WHERE delivery.request_id = "LiteLLM_SpendLogs".request_id) OR "startTime" < ($3::timestamptz AT TIME ZONE 'UTC')), 0.0) AS before_batch FROM "LiteLLM_SpendLogs" WHERE api_key = $1 AND "startTime" >= ($2::timestamptz AT TIME ZONE 'UTC') AND NOT EXISTS (SELECT 1 FROM "LiteLLM_SpendLogDelivery" delivery WHERE delivery.request_id = "LiteLLM_SpendLogs".request_id AND delivery.state IN ('pending', 'parked'))
) AS result
