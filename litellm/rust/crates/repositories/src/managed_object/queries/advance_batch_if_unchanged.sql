UPDATE "LiteLLM_ManagedObjectTable"
SET file_object = $4, status = $5, updated_by = $6, updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
WHERE unified_object_id = $1 AND status IS NOT DISTINCT FROM $2::text
  AND ($3::timestamptz IS NULL OR updated_at < ($3 AT TIME ZONE 'UTC'))
