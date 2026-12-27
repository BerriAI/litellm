UPDATE "LiteLLM_ManagedObjectTable"
SET status = 'stale_expired', updated_at = (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
WHERE id = $1 AND batch_processed = false
  AND status <> ALL($2::text[])
