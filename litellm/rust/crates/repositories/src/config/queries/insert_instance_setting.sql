INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES ($1, to_jsonb($2::text))
ON CONFLICT (param_name) DO NOTHING
