UPDATE "LiteLLM_ManagedObjectTable"
SET batch_processed = true, updated_at = (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
WHERE id = $1 AND batch_processed = false
