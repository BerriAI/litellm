SELECT lens_self_opted_out AS opted_out, lens_admin_excluded AS excluded
FROM "LiteLLM_UserTable"
WHERE user_id = $1
