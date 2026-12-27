UPDATE "LiteLLM_PolicyTable" AS r
SET "version_status" = $3,
    "updated_at" = ($4::timestamptz AT TIME ZONE 'UTC'),
    "updated_by" = $5
WHERE r."policy_name" = $1
  AND r."version_status" = $2
