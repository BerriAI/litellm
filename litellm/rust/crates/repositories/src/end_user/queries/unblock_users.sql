UPDATE "LiteLLM_EndUserTable" SET blocked = false WHERE user_id = ANY($1::text[])
