SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT model_id, model_name, (CASE jsonb_typeof(litellm_params) WHEN 'string' THEN (litellm_params #>> '{}')::jsonb ELSE litellm_params END) ->> 'model' AS model,
       ((CASE jsonb_typeof(litellm_params) WHEN 'string' THEN (litellm_params #>> '{}')::jsonb ELSE litellm_params END) -> 'tags')::text AS tags
FROM "LiteLLM_ProxyModelTable"
WHERE model_id = $2
   OR model_name = COALESCE($1::text, (SELECT model_name FROM "LiteLLM_ProxyModelTable" WHERE model_id = $2))
) AS result
