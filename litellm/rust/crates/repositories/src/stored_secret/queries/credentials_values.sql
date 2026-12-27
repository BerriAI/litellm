SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT "credential_values" FROM "LiteLLM_CredentialsTable"
) AS result
