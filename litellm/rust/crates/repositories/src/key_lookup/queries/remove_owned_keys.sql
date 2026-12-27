DELETE FROM "LiteLLM_VerificationToken" WHERE token = ANY($1::text[]) AND ($2::text IS NULL OR user_id = $2)
