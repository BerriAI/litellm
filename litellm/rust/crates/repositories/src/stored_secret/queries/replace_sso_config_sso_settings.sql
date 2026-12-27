UPDATE "LiteLLM_SSOConfig"
SET "sso_settings" = $1::text::jsonb
WHERE "id" = $2 AND "sso_settings" = $3::text::jsonb
