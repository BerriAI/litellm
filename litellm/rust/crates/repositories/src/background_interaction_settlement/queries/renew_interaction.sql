UPDATE "LiteLLM_BackgroundInteractionSettlement" SET claimed_at = ($3::timestamptz AT TIME ZONE 'UTC')
WHERE interaction_id = $1 AND claimed_by = $2 AND settled_at IS NULL
