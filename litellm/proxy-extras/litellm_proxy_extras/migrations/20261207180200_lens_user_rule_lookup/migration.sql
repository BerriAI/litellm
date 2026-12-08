CREATE INDEX CONCURRENTLY IF NOT EXISTS "Lens_user_rule_lookup_idx" ON "LiteLLM_UserTable"
    ((CASE WHEN (lens_collection_rule) IS NULL THEN 0 ELSE 1 END), (lower(COALESCE(user_email,user_alias,user_id)) COLLATE "C"), user_id);
