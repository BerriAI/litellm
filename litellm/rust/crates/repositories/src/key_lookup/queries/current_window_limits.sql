SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT budget_limits FROM "LiteLLM_VerificationToken" WHERE "token" = $1::text
) AS result
