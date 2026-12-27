UPDATE "LiteLLM_ManagedObjectTable" AS r
SET "status" = $2,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."id" = ANY($1::text[])
