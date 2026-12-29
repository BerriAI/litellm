SELECT credential_name,
       display_name,
       credential_values AS "credential_values: RawJson",
       credential_info AS "credential_info: RawJson"
FROM "LiteLLM_CredentialsTable"
WHERE credential_name = $1
