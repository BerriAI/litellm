INSERT INTO "LiteLLM_ProxyModelTable" (
    model_id,
    model_name,
    litellm_params,
    model_info,
    blocked,
    created_at,
    created_by,
    updated_at,
    updated_by
)
VALUES (
    $1,
    $2,
    $3,
    $4,
    $5,
    NOW() AT TIME ZONE 'UTC',
    $6,
    NOW() AT TIME ZONE 'UTC',
    $6
)
ON CONFLICT (model_id) DO NOTHING
RETURNING model_id,
          model_name,
          litellm_params AS "litellm_params: RawJson",
          model_info AS "model_info: RawJson",
          blocked,
          created_at,
          created_by,
          updated_at,
          updated_by
