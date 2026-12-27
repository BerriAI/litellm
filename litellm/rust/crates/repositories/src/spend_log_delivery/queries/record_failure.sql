WITH result AS (
WITH failed AS (
    SELECT delivery.delivery_id
    FROM "LiteLLM_SpendLogDelivery" AS delivery
    JOIN jsonb_to_recordset($1::jsonb) AS claimed(delivery_id text, attempts integer)
      ON claimed.delivery_id = delivery.delivery_id AND claimed.attempts = delivery.attempts
    WHERE delivery.state = 'pending'
    ORDER BY delivery.delivery_id
    FOR UPDATE OF delivery
)
UPDATE "LiteLLM_SpendLogDelivery" AS delivery
SET attempts = attempts + 1, last_error = $2,
    next_attempt_at = (NOW() AT TIME ZONE 'UTC') + make_interval(secs => LEAST(300, 4 * power(2, LEAST(attempts, 8)))),
    state = CASE WHEN delivery.attempts + 1 >= $3::integer
        THEN 'parked'::"AccountingDeliveryState" ELSE 'pending'::"AccountingDeliveryState" END
FROM failed
WHERE delivery.delivery_id = failed.delivery_id
RETURNING delivery.delivery_id, delivery.attempts
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
