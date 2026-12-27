UPDATE "LiteLLM_ManagedObjectTable" AS r
SET "model_object_id" = $2,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."id" = $1
