SELECT jsonb_build_object('credential_id', "credential_id", 'credential_values', "credential_values") AS "row!: crate::RawJson"
FROM "LiteLLM_CredentialsTable"
WHERE "credential_values" IS NOT NULL
