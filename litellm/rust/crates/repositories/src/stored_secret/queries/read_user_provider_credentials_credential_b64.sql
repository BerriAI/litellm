SELECT jsonb_build_object('id', "id", 'credential_b64', "credential_b64") AS "row!: crate::RawJson"
FROM "LiteLLM_UserProviderCredentials"
WHERE "credential_b64" IS NOT NULL
