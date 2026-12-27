DELETE FROM "LiteLLM_UserProviderCredentials" AS r
WHERE r."credential_name" = $1
