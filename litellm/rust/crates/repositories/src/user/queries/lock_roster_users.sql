SELECT user_id FROM "LiteLLM_UserTable"
WHERE user_id = ANY($1::text[]) ORDER BY user_id COLLATE "C" FOR UPDATE
