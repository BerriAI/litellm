UPDATE "LiteLLM_UserTable" SET user_role = $1, updated_at = (NOW() AT TIME ZONE 'UTC') WHERE user_id = ANY($2::text[])
