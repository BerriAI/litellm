UPDATE "LiteLLM_UserTable" AS r
SET "budget_reset_at" = ($2::timestamptz AT TIME ZONE 'UTC'),
    "spend" = $3,
    "updated_at" = (now() AT TIME ZONE 'UTC')
WHERE r."user_id" = $1
  AND r."budget_reset_at" IS NULL
