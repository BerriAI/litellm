DELETE FROM "LiteLLM_ProxyWorkerHeartbeat"
WHERE last_heartbeat_at < (NOW() AT TIME ZONE 'UTC') - make_interval(secs => $1)
