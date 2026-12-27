SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT CASE
    WHEN EXISTS (SELECT 1 FROM "LiteLLM_DeletedVerificationToken" WHERE token = $1) THEN 'retired'
    WHEN EXISTS (SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = $1) THEN 'active'
    WHEN EXISTS (SELECT 1 FROM "LiteLLM_VerificationToken" WHERE key_alias = $2) THEN 'retired'
    ELSE 'missing'
END AS state
) AS result
