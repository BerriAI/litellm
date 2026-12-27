DELETE FROM "LiteLLM_UserTable" WHERE user_id = ANY($1::text[])
