SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT user_email FROM "LiteLLM_UserTable" WHERE user_id = ANY($1::text[])
) AS result
