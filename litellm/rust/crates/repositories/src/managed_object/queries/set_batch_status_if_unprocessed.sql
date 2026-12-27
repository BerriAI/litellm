UPDATE "LiteLLM_ManagedObjectTable" AS r
SET "batch_processed" = $3,
    "status" = $4,
    "file_object" = $5,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."id" = $1
  AND r."batch_processed" = $2
