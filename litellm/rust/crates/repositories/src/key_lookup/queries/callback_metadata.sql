SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT "token", "metadata" FROM "LiteLLM_VerificationToken"
) AS result
