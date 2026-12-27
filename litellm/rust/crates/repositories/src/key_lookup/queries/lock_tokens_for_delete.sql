SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT 1 AS locked FROM "LiteLLM_VerificationToken" WHERE token = ANY($1::text[]) ORDER BY token COLLATE "C" FOR UPDATE
) AS result
