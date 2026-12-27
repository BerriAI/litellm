INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES ($1, $2::text::jsonb)
ON CONFLICT (param_name) DO UPDATE SET param_value = EXCLUDED.param_value
