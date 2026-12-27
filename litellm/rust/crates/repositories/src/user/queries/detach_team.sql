UPDATE "LiteLLM_UserTable"
SET teams = array_remove(teams, $1), updated_at = (NOW() AT TIME ZONE 'UTC')
WHERE user_id = ANY($2::text[])
