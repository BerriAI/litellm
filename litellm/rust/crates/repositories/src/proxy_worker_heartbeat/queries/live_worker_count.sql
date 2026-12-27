SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT COUNT(*)::int AS live_workers FROM "LiteLLM_ProxyWorkerHeartbeat"
    WHERE last_heartbeat_at > (NOW() AT TIME ZONE 'UTC') - make_interval(secs => $1)
) AS result
