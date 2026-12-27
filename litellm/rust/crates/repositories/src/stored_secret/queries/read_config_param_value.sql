SELECT jsonb_build_object('param_name', "param_name", 'param_value', "param_value") AS "row!: crate::RawJson"
FROM "LiteLLM_Config"
WHERE "param_value" IS NOT NULL
