SELECT jsonb_build_object('id', "id", 'values_b64', "values_b64") AS "row!: crate::RawJson"
FROM "LiteLLM_MCPUserEnvVars"
WHERE "values_b64" IS NOT NULL
