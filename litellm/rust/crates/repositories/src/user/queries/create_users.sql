INSERT INTO "LiteLLM_UserTable" AS r ("user_id", "user_email", "user_alias", "user_role", "team_id", "max_budget", "spend", "models", "metadata", "max_parallel_requests", "tpm_limit", "rpm_limit", "budget_duration", "budget_reset_at", "allowed_cache_controls", "sso_user_id", "object_permission_id", "teams", "model_max_budget", "updated_at")
SELECT v."user_id",
        v."user_email",
        v."user_alias",
        v."user_role",
        v."team_id",
        v."max_budget",
        CASE WHEN batch.item ? 'spend' THEN v."spend" ELSE 0.0 END,
        v."models",
        CASE WHEN batch.item ? 'metadata' THEN (batch.item ->> 'metadata')::jsonb ELSE '{}'::jsonb END,
        v."max_parallel_requests",
        v."tpm_limit",
        v."rpm_limit",
        v."budget_duration",
        v."budget_reset_at",
        CASE WHEN batch.item ? 'allowed_cache_controls' THEN v."allowed_cache_controls" ELSE '{}' END,
        v."sso_user_id",
        v."object_permission_id",
        CASE WHEN batch.item ? 'teams' THEN v."teams" ELSE '{}' END,
        CASE WHEN batch.item ? 'model_max_budget' THEN (batch.item ->> 'model_max_budget')::jsonb ELSE '{}'::jsonb END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_array_elements($1::jsonb) AS batch(item)
CROSS JOIN LATERAL jsonb_populate_record(NULL::"LiteLLM_UserTable", batch.item) AS v
