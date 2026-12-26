SELECT user_id
FROM "LiteLLM_UserTable"
WHERE user_id = $1
   OR sso_user_id = $2
   OR lower(user_email) = lower($3)
ORDER BY user_id
LIMIT 2
