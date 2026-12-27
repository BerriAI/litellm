UPDATE "LiteLLM_ManagedObjectTable" AS r
SET "status" = $3,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."id" = $1
  AND r."status" IS NOT DISTINCT FROM $2
