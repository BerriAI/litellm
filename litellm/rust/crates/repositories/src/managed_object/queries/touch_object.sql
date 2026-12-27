UPDATE "LiteLLM_ManagedObjectTable" AS r
SET "updated_by" = $2,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."unified_object_id" = $1
