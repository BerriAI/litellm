UPDATE "LiteLLM_VerificationToken" SET key_id = $2, updated_at = (now() AT TIME ZONE 'UTC') WHERE token = $1 AND key_id IS NULL
