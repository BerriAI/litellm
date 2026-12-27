UPDATE "LiteLLM_Config"
SET "param_value" = $1::text::jsonb
WHERE "param_name" = $2 AND "param_value" = $3::text::jsonb
