UPDATE "LiteLLM_UserTable" SET budget_limits = $3::text::jsonb, updated_at = (NOW() AT TIME ZONE 'UTC')
WHERE "user_id" = $1::text
    AND COALESCE(budget_limits::jsonb, 'null'::jsonb) = $2::text::jsonb
