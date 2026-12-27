UPDATE "LiteLLM_ManagedFileTable"
SET file_object = $3, updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
WHERE unified_file_id = $1 AND ($2::jsonb IS NULL OR file_object = $2)
