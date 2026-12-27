UPDATE "LiteLLM_ConfigOverrides"
SET "config_value" = $1::text::jsonb
WHERE "config_type" = $2 AND "config_value" = $3::text::jsonb
