UPDATE "LiteLLM_ProxyModelTable"
SET blocked = $2,
    updated_at = NOW() AT TIME ZONE 'UTC',
    updated_by = $3
WHERE model_id = $1
RETURNING model_id,
          model_name,
          litellm_params AS "litellm_params: RawJson",
          model_info AS "model_info: RawJson",
          blocked,
          created_at,
          created_by,
          updated_at,
          updated_by
