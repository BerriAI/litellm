UPDATE "LiteLLM_CredentialsTable"
SET "credential_values" = $1::text::jsonb
WHERE "credential_id" = $2 AND "credential_values" = $3::text::jsonb
