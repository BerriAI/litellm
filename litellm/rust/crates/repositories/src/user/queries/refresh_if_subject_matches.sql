UPDATE "LiteLLM_UserTable" AS r
SET ("user_email", "user_alias", "user_role", "sso_user_id", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'user_email' THEN v."user_email" ELSE r."user_email" END,
        CASE WHEN $2::jsonb ? 'user_alias' THEN v."user_alias" ELSE r."user_alias" END,
        CASE WHEN $2::jsonb ? 'user_role' THEN v."user_role" ELSE r."user_role" END,
        CASE WHEN $2::jsonb ? 'sso_user_id' THEN v."sso_user_id" ELSE r."sso_user_id" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_UserTable", $2::jsonb) AS v
)
WHERE r."user_id" = $1
  AND r.sso_user_id IS NOT DISTINCT FROM $3::text
