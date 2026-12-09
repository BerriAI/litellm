DELETE FROM "LiteLLM_UserIdentity"
WHERE identity = $1
RETURNING user_id
