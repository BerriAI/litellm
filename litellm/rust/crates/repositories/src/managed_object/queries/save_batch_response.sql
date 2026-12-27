UPDATE "LiteLLM_ManagedObjectTable"
SET status = COALESCE($2::text, status), file_object = $3::text::jsonb,
    updated_at = ($4::timestamptz AT TIME ZONE 'UTC')
WHERE unified_object_id = $1
