UPDATE "LiteLLM_SpendLogDelivery" AS delivery
SET request_id = moved.request_id
FROM jsonb_to_recordset($1::jsonb) AS moved(delivery_id text, request_id text)
WHERE delivery.delivery_id = moved.delivery_id
