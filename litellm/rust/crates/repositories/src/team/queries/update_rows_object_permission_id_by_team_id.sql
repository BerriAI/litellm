UPDATE "LiteLLM_TeamTable" AS r
SET "object_permission_id" = $2,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."team_id" = $1
  AND r."object_permission_id" IS NULL
