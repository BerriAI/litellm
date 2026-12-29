UPDATE "LiteLLM_UserTable"
SET lens_self_opted_out = COALESCE($2, lens_self_opted_out),
    lens_admin_excluded = COALESCE($3, lens_admin_excluded)
WHERE user_id = $1
RETURNING lens_self_opted_out AS opted_out, lens_admin_excluded AS excluded
