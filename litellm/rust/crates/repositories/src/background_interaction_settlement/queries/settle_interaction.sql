UPDATE "LiteLLM_BackgroundInteractionSettlement" SET settled_at = ($2::timestamptz AT TIME ZONE 'UTC'), outcome = $3, create_context = '{}'::jsonb
WHERE interaction_id = $1
