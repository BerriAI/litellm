UPDATE "LiteLLM_VerificationToken"
SET "metadata" = $1::text::jsonb
WHERE "token" = $2 AND "metadata" = $3::text::jsonb
