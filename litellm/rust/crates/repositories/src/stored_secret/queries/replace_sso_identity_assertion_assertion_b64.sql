UPDATE "LiteLLM_SSOIdentityAssertion"
SET "assertion_b64" = $1
WHERE "user_id" = $2 AND "assertion_b64" = $3
