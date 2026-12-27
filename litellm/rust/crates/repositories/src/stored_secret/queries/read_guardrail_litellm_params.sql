SELECT jsonb_build_object('guardrail_id', "guardrail_id", 'litellm_params', "litellm_params") AS "row!: crate::RawJson"
FROM "LiteLLM_GuardrailsTable"
WHERE "litellm_params" IS NOT NULL
  AND "litellm_params"::text LIKE '%' || $1 || '%'
