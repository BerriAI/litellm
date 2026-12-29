UPDATE "LiteLLM_ProxyModelTable"
SET model_info = $2,
    updated_at = NOW() AT TIME ZONE 'UTC'
WHERE model_id = $1
