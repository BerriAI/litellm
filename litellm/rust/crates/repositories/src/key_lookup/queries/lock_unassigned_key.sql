SELECT EXISTS (
    SELECT 1 FROM "LiteLLM_VerificationToken"
    WHERE token = $1 AND project_id IS NULL AND team_id IS NOT DISTINCT FROM $2::text
      AND COALESCE(models, ARRAY[]::text[]) = $3::text[]
      AND max_budget IS NOT DISTINCT FROM $4::float8
      AND object_permission_id IS NOT DISTINCT FROM $5::text
    FOR UPDATE
) AS "matches!"
