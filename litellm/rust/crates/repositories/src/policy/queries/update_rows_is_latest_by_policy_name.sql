UPDATE "LiteLLM_PolicyTable" AS r
SET "is_latest" = $2,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."policy_name" = $1
