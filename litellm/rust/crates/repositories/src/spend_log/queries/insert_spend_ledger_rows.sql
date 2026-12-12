INSERT INTO "LiteLLM_SpendLedger" (delivery_id, request_id, accounting_payload, is_batch, created_at)
SELECT inputs.delivery_id, inputs.request_id, inputs.accounting_payload, inputs.is_batch, (NOW() AT TIME ZONE 'UTC')
FROM jsonb_to_recordset($1::jsonb)
    AS inputs(delivery_id text, request_id text, accounting_payload jsonb, is_batch boolean)
WHERE NOT EXISTS (SELECT 1 FROM "LiteLLM_SpendLogDelivery" AS delivery WHERE delivery.delivery_id = inputs.delivery_id)
  AND NOT (inputs.is_batch AND EXISTS (SELECT 1 FROM "LiteLLM_SpendLogs" AS logged
        WHERE logged.request_id = inputs.request_id AND logged.status = 'success' AND logged.spend > 0))
ON CONFLICT (delivery_id) DO NOTHING RETURNING delivery_id
