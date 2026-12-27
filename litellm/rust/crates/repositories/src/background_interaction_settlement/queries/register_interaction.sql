INSERT INTO "LiteLLM_BackgroundInteractionSettlement" (interaction_id, custom_llm_provider, create_context, created_at)
VALUES ($1, $2, $3, ($4::timestamptz AT TIME ZONE 'UTC'))
