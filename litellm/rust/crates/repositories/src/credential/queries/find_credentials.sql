SELECT credential_name,
       credential_values AS "credential_values: RawJson",
       credential_info AS "credential_info: RawJson"
FROM "LiteLLM_CredentialsTable"
WHERE user_id IS NULL AND team_id IS NULL AND organization_id IS NULL
