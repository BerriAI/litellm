SELECT jsonb_build_object('model_id', "model_id", 'litellm_params', "litellm_params") AS "row!: crate::RawJson"
FROM "LiteLLM_ProxyModelTable"
WHERE "litellm_params" IS NOT NULL
