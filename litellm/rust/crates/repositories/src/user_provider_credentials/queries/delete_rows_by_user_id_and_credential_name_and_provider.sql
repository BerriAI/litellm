DELETE FROM "LiteLLM_UserProviderCredentials" AS r
WHERE r."user_id" = $1
  AND r."credential_name" = $2
  AND r."provider" = $3
