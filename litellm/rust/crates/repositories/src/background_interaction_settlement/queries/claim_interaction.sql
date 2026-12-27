UPDATE "LiteLLM_BackgroundInteractionSettlement" SET claimed_by = $2, claimed_at = ($3::timestamptz AT TIME ZONE 'UTC')
WHERE interaction_id = $1
  AND (($4::timestamptz IS NULL AND claimed_at IS NULL)
       OR (settled_at IS NULL AND claimed_at < ($4::timestamptz AT TIME ZONE 'UTC')))
