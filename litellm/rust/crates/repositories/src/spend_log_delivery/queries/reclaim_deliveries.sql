SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT delivery.delivery_id, delivery.attempts
FROM "LiteLLM_SpendLogDelivery" AS delivery
JOIN jsonb_to_recordset($1::jsonb) AS claimed(delivery_id text, attempts integer)
  ON claimed.delivery_id = delivery.delivery_id AND claimed.attempts = delivery.attempts
WHERE delivery.state = 'pending' AND delivery.next_attempt_at <= (NOW() AT TIME ZONE 'UTC')
ORDER BY delivery.delivery_id FOR UPDATE OF delivery SKIP LOCKED
) AS result
