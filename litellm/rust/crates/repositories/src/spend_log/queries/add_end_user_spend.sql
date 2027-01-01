INSERT INTO "LiteLLM_EndUserTable" (user_id, spend, blocked)
VALUES ($1, $2, false)
ON CONFLICT (user_id) DO UPDATE SET spend = "LiteLLM_EndUserTable".spend + EXCLUDED.spend
