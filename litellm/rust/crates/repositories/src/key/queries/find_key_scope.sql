SELECT user_id,
       allowed_scope
FROM "LiteLLM_VerificationToken"
WHERE token = $1
