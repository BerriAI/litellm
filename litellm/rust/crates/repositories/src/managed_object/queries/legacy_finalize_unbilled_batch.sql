UPDATE "LiteLLM_ManagedObjectTable"
SET status = $3, file_object = $4::text::jsonb, updated_at = (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
WHERE id = $1 AND updated_at = ($2::timestamptz AT TIME ZONE 'UTC')
