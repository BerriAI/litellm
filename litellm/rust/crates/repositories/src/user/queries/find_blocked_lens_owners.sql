SELECT user_id
FROM "LiteLLM_UserTable"
WHERE (lens_self_opted_out OR lens_admin_excluded)
  AND user_id = ANY($1)
