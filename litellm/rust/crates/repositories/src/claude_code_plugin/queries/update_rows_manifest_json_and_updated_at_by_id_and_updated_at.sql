UPDATE "LiteLLM_ClaudeCodePluginTable" AS r
SET "manifest_json" = $3,
    "updated_at" = ($4::timestamptz AT TIME ZONE 'UTC')
WHERE r."id" = $1
  AND r."updated_at" IS NOT DISTINCT FROM ($2::timestamptz AT TIME ZONE 'UTC')
