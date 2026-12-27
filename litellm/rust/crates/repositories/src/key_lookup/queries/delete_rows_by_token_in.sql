DELETE FROM "LiteLLM_VerificationToken" WHERE "token" = ANY($1::text[])
