UPDATE "LiteLLM_ProxyModelTable"
SET "litellm_params" = $1::text::jsonb
WHERE "model_id" = $2 AND "litellm_params" = $3::text::jsonb
