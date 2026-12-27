SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT "credential_b64" FROM "LiteLLM_MCPUserCredentials"
) AS result
