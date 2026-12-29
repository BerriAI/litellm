SELECT user_id
FROM "LiteLLM_UserTable"
WHERE lens_admin_excluded
  AND ($1::text IS NULL OR user_id > $1)
ORDER BY user_id
LIMIT $2
