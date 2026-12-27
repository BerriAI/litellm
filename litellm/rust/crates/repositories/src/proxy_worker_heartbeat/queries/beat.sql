INSERT INTO "LiteLLM_ProxyWorkerHeartbeat" AS mine
    (worker_id, hostname, started_at, last_heartbeat_at, newest_migration, newest_migration_stable_since)
VALUES (
    $1, $2, (NOW() AT TIME ZONE 'UTC'), (NOW() AT TIME ZONE 'UTC'), $3::text,
    CASE WHEN EXISTS (
        SELECT 1 FROM "LiteLLM_ProxyWorkerHeartbeat" AS other
        WHERE other.last_heartbeat_at > (NOW() AT TIME ZONE 'UTC') - make_interval(secs => $4::int)
            AND other.newest_migration IS DISTINCT FROM $3::text
    ) THEN (NOW() AT TIME ZONE 'UTC') ELSE COALESCE((
        SELECT MAX(peer.newest_migration_stable_since) FROM "LiteLLM_ProxyWorkerHeartbeat" AS peer
        WHERE peer.last_heartbeat_at > (NOW() AT TIME ZONE 'UTC') - make_interval(secs => $4::int) AND peer.worker_id <> $1
    ), (NOW() AT TIME ZONE 'UTC')) END
)
ON CONFLICT (worker_id) DO UPDATE SET
    last_heartbeat_at = (NOW() AT TIME ZONE 'UTC'),
    newest_migration = EXCLUDED.newest_migration,
    newest_migration_stable_since = CASE WHEN EXISTS (
        SELECT 1 FROM "LiteLLM_ProxyWorkerHeartbeat" AS other
        WHERE other.last_heartbeat_at > (NOW() AT TIME ZONE 'UTC') - make_interval(secs => $4::int)
            AND other.newest_migration IS DISTINCT FROM $3::text
    ) THEN (NOW() AT TIME ZONE 'UTC') ELSE COALESCE(mine.newest_migration_stable_since, (NOW() AT TIME ZONE 'UTC')) END
