INSERT INTO "LiteLLM_RetiredAgent" ("original_agent_id") VALUES ($1) ON CONFLICT ("original_agent_id") DO NOTHING
