WITH deferred AS (
    SELECT delivery.delivery_id
    FROM "LiteLLM_SpendLogDelivery" AS delivery
    JOIN jsonb_to_recordset($1::jsonb) AS claimed(delivery_id text, attempts integer)
      ON claimed.delivery_id = delivery.delivery_id AND claimed.attempts = delivery.attempts
    WHERE delivery.state = 'pending' AND delivery.next_attempt_at <= (NOW() AT TIME ZONE 'UTC')
    ORDER BY delivery.delivery_id
    FOR UPDATE OF delivery SKIP LOCKED
)
UPDATE "LiteLLM_SpendLogDelivery" AS delivery
SET next_attempt_at = (NOW() AT TIME ZONE 'UTC') + make_interval(secs => 10 * (0.5 + random())), last_error = $2
FROM deferred
WHERE delivery.delivery_id = deferred.delivery_id
