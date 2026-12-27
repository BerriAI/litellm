UPDATE "LiteLLM_VerificationToken" AS r
SET ("tpm_limit", "rpm_limit", "models", "max_budget", "settings_updated_at", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'tpm_limit' THEN v."tpm_limit" ELSE r."tpm_limit" END,
        CASE WHEN $2::jsonb ? 'rpm_limit' THEN v."rpm_limit" ELSE r."rpm_limit" END,
        CASE WHEN $2::jsonb ? 'models' THEN v."models" ELSE r."models" END,
        CASE WHEN $2::jsonb ? 'max_budget' THEN v."max_budget" ELSE r."max_budget" END,
        CASE WHEN $2::jsonb ? 'settings_updated_at' THEN v."settings_updated_at" ELSE r."settings_updated_at" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_VerificationToken", $2::jsonb) AS v
)
WHERE r."token" = $1
  AND r.key_id = $3
