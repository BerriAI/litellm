SELECT identity
FROM "LiteLLM_UserIdentity"
WHERE user_id = $1
ORDER BY identity
