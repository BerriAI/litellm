WITH result AS (
INSERT INTO "LiteLLM_CronJob" AS lease (cronjob_id, pod_id, status, last_updated, ttl)
VALUES ('accounting_delivery', $1, 'ACTIVE', (NOW() AT TIME ZONE 'UTC'),
    (NOW() AT TIME ZONE 'UTC') + make_interval(secs => $2::double precision))
ON CONFLICT (cronjob_id) DO UPDATE
SET pod_id = EXCLUDED.pod_id, status = EXCLUDED.status, last_updated = EXCLUDED.last_updated, ttl = EXCLUDED.ttl
WHERE lease.ttl <= (NOW() AT TIME ZONE 'UTC')
RETURNING lease.last_updated::text AS taken_at
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
