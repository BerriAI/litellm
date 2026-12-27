SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT delivery_id, attempts, accounting_payload::text AS accounting_payload
FROM "LiteLLM_SpendLogDelivery"
WHERE state = 'pending' AND attempts <= 0 AND next_attempt_at <= (NOW() AT TIME ZONE 'UTC')
ORDER BY next_attempt_at, delivery_id LIMIT $1::integer FOR UPDATE SKIP LOCKED
) AS result
