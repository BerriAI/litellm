UPDATE "LiteLLM_UserTable" AS r
SET "metadata" = $2,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."user_id" = $1
