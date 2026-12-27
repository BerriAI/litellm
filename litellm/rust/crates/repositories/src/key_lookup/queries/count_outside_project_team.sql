SELECT COUNT(*) AS "count!" FROM "LiteLLM_VerificationToken"
WHERE project_id = $1 AND team_id IS DISTINCT FROM $2::text
