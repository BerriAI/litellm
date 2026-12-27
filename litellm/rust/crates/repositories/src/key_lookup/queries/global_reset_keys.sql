SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT token AS id FROM "LiteLLM_VerificationToken" WHERE token > $1 ORDER BY token LIMIT $2
) AS result
