UPDATE "LiteLLM_ManagedObjectTable"
SET status = 'stale_expired', updated_at = (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
WHERE id = $1 AND updated_at = ($2::timestamptz AT TIME ZONE 'UTC')
  AND status <> ALL($3::text[])
