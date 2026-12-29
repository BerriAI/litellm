SELECT token
FROM "LiteLLM_VerificationToken"
WHERE user_id = $1
  AND team_id IS NOT DISTINCT FROM $2
  AND team_id IS DISTINCT FROM $3
  AND expires IS NULL
  AND blocked IS NOT TRUE
  AND (
      CASE jsonb_typeof(metadata)
          WHEN 'string' THEN (metadata #>> '{}')::jsonb
          ELSE metadata
      END
  ) -> 'auto_registered' IS DISTINCT FROM 'true'::jsonb
ORDER BY created_at DESC
LIMIT 1
