DELETE FROM "LiteLLM_PromptTable" WHERE prompt_id = $1 AND ($2::text IS NULL OR environment = $2)
