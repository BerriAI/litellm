UPDATE "LiteLLM_UserTable"
SET "metadata" = $1::text::jsonb
WHERE "user_id" = $2 AND "metadata" = $3::text::jsonb
