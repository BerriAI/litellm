SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT "values_b64" FROM "LiteLLM_MCPUserEnvVars"
) AS result
